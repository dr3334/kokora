"""Titan 1 P13: pair cold service/model requests with a resident request, then archive AudioTrack data."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import queue
import re
import secrets
import shlex
import subprocess
import threading
import wave

import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
EXPS=HERE.parent
P0=EXPS/"p0-ort-offline-20261206"
REUSE="/data/local/tmp/kokora.p0p5.V3IhLD/offline"
P12=EXPS/"p12/titan1-cold-01"
APP="kokoro.p13"
INSTRUMENT=APP+"/"+APP+".Bench"
ARCHIVES={32:"vocoder/bucket32-fold/late.dla",65:"waveopt/release65/wave.dla",
          128:"vocoder/bucket128-fold/late.dla",200:"vocoder/bucket200-fold-fp16io/late.dla"}


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def dump(path,obj):
    path.write_text(json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False)+"\n",encoding="utf-8")


def quant(vals):
    vals=[v for v in vals if v is not None]
    if not vals: return None
    return dict(n=len(vals),p50=float(np.median(vals)),p95=float(np.percentile(vals,95)))


def pcm16(waveform):
    a=np.frombuffer(waveform,dtype="<f4")
    if not len(a) or not np.isfinite(a).all(): raise ValueError("Invalid FP32 reference")
    return np.rint(np.clip(a,-1,1)*32767).astype("<i2").tobytes()


def one_pair(out, tag, fixture, expect_fallback, adb, remote, shell, log_command):
    token=secrets.token_hex(16)
    worker=[adb[0],*adb[1:],"shell","-T",
            f"cd {remote} && exec /system/bin/timeout 90 env LD_LIBRARY_PATH=. taskset f0 "
            +shlex.join([f"{remote}/p13-worker","0",token,"verified.onnx",
                        "missing.ort" if expect_fallback else "verified.ort","voice.bin","short","long","2"])]
    log_command(worker,token)
    with (out/f"{tag}.worker.log").open("w",encoding="utf-8") as err:
        p=subprocess.Popen(worker,stdout=subprocess.PIPE,stderr=err,text=True,encoding="utf-8",errors="replace")
        ready=queue.Queue(maxsize=1)
        waiter=threading.Thread(target=lambda:ready.put(p.stdout.readline()),daemon=True)
        waiter.start()
        try:
            line=ready.get(timeout=10).strip()
            (out/f"{tag}.worker-ready.txt").write_text(line+"\n",encoding="utf-8")
            match=re.fullmatch(r"READY ([1-9][0-9]{0,4})",line)
            if not match or int(match[1])>65535: raise RuntimeError(f"Bad P13 worker readiness: {line}")
            args=[*adb,"shell","-T","am","instrument","-w","-r","-e","port",match[1],"-e","token",token,
                  "-e","fixture",fixture,"-e","expect_fallback","1" if expect_fallback else "0",INSTRUMENT]
            log_command(args,token)
            r=subprocess.run(args,capture_output=True,text=True,encoding="utf-8",errors="replace",timeout=80)
            text=(r.stdout+r.stderr).replace(token,"<pair-secret>")
            (out/f"{tag}.app.log").write_text(text,encoding="utf-8")
            data=[json.loads(l.split("=",1)[1]) for l in r.stdout.splitlines()
                  if l.startswith("INSTRUMENTATION_STATUS: p13_json=")]
            if r.returncode or "INSTRUMENTATION_CODE: -1" not in text or len(data)!=2:
                raise RuntimeError(f"{tag}: instrumentation failed; {text[-3200:]}")
            if p.wait(timeout=10): raise RuntimeError(f"Native worker failed after pair: {tag}")
            assert [x["lifecycle"] for x in data]==["cold","resident"]
            assert data[0]["app_pid"]==data[1]["app_pid"]
            for i,x in enumerate(data):
                assert x["fixture"]==fixture and x["pcm_bit_exact"]
                assert x["native"]["request_no"]==i+1 and x["native"]["session_load_count"]==1
                assert x["native"]["session_created"]==(i==0) and x["native"]["fallback"]==expect_fallback
                assert x["native"]["frames"]==([26] if fixture=="short" else [127,127])
                assert x["frames_written"]==x["frames_played"]==(15600 if fixture=="short" else 152400)
            return data
        finally:
            if p.poll() is None:
                # Never kill another process; timeout owns this isolated worker process.
                p.terminate()
                p.wait(timeout=8)


def summarize(rows):
    fields=("first_present_ms","onset_present_ms","last_present_ms","first_pcm_ms","last_write_ms",
            "head_eos_observed_ms","binding_ms","java_entry_ms","app_peak_rss_kib","app_pss_kib",
            "underruns_during_content","underruns_after_final_write")
    result=dict(n=len(rows))
    for k in fields: result[k]=quant([s.get(k) for s in rows])
    result.update(
        timestamp_valid_n=sum(x["timestamp_valid"] for x in rows),
        nonmuted_speaker_n=sum(x["route_type"]==2 and x["stream_volume"]>0 and not x["stream_muted"] for x in rows),
        route_types=sorted({x["route_type"] for x in rows}),
        route_change_n=sum(x["route_changed"] for x in rows),
        volume=sorted({x["stream_volume"] for x in rows}),
        content_underrun_trials=sum(x["underruns_during_content"]>0 for x in rows),
        content_underruns=sum(x["underruns_during_content"] for x in rows),
        drain_only_underruns=sum(x["underruns_after_final_write"] for x in rows),
        max_app_rss_kib=max(x["app_peak_rss_kib"] for x in rows),
        max_worker_rss_kib=max(x["native"]["peak_rss_kib"] for x in rows),
        worker_pss_kib=quant([x["native"]["pss_kib"] for x in rows]),
        session_ms=quant([x["native"]["session_ms"] for x in rows]),
        native_generation_ms=quant([x["native"]["generation_ms"] for x in rows]),
        temperature_c=[min(x["battery_temp_c"] for x in rows),max(x["battery_temp_c"] for x in rows)],
        frames=rows[0]["native"]["frames"],
        samples=rows[0]["frames_written"],
        pcm_bit_exact=all(x["pcm_bit_exact"] for x in rows),
    )
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dest",type=Path,required=True)
    p.add_argument("--serial")
    p.add_argument("--pairs",type=int,default=30)
    p.add_argument("--smoke",action="store_true")
    p.add_argument("--temporary-media-volume",type=int,choices=range(1,5),
                   help="Only with explicit owner approval; restore original index on exit")
    p.add_argument("--allow-muted",action="store_true",help="Diagnostic hardware presentation with no audible claim")
    a=p.parse_args()
    if not a.smoke and a.pairs<30: p.error("need ≥30 pairs per fixture")
    out=a.dest.resolve()
    out.mkdir(parents=True,exist_ok=False)
    adb=["adb","-s",a.serial] if a.serial else ["adb"]

    def log_command(args,token=None):
        with (out/"commands.jsonl").open("a",encoding="utf-8") as f:
            f.write(json.dumps([str(x).replace(token,"<pair-secret>") if token else str(x) for x in args])+"\n")

    def call(*cmd,binary=False):
        args=[*adb,*map(str,cmd)]
        log_command(args)
        proc=subprocess.run(args,capture_output=True,timeout=150)
        if proc.returncode: raise RuntimeError(f"{args!r}: {proc.stderr.decode(errors='replace')}")
        return proc.stdout if binary else proc.stdout.decode("utf-8",errors="replace")

    def shell(cmd): return call("shell","-T",cmd)

    def volume():
        reply=shell("cmd media_session volume --stream 3 --get")
        value=re.search(r"volume is (\d+)",reply)
        if not value: raise RuntimeError(reply)
        return int(value[1])

    info=shell("getprop ro.product.model; getprop ro.board.platform; getprop ro.build.version.sdk; pm path kokoro.p13")
    assert info.splitlines()[1]=="mt6897" and "package:" in info, info
    (out/"device.txt").write_text(info,encoding="utf-8")
    original=volume()
    if not (a.smoke or a.allow_muted or a.temporary_media_volume or original):
        p.error("media volume is 0; choose audible test or explicitly authorize a muted timestamp test")

    remote=shell("mktemp -d /data/local/tmp/kokora.p13.XXXXXX").strip()
    if not re.fullmatch(r"/data/local/tmp/kokora\.p13\.[A-Za-z0-9]+",remote): raise RuntimeError(remote)
    dump(out/"staging.json",dict(scratch=remote,original_media_volume=original))
    prep=f"cd {remote} && "
    files={
        "p13-worker":(HERE/"native/build/p13-worker",None),
        "p0-cli":(P0/"kokora",f"{REUSE}/native"),
        "verified.onnx":(P0/"smart-optimized.onnx",f"{REUSE}/smart-verified.onnx"),
        "verified.ort":(EXPS/"p6-p11/p10/smart-lab.ort",None),
        "libonnxruntime.so":(ROOT/"hybrid/build/jni/arm64-v8a/libonnxruntime.so",f"{REUSE}/libonnxruntime.so"),
        "voice.bin":(ROOT/"models/kokoro-v1.0/voices/af_heart.bin",f"{REUSE}/../af_heart.bin"),
    }
    for cap, source in ARCHIVES.items():
        name=f"generator_{cap}.dla"
        files[name]=(ROOT/source,f"{REUSE}/{name}")

    restore=False
    try:
        manifest={}
        for name,(path,prior) in files.items():
            fingerprint=sha(path)
            got=shell(f"if test -f {shlex.quote(prior)}; then sha256sum {shlex.quote(prior)}; fi").split() if prior else []
            reuse=bool(got and got[0]==fingerprint)
            if reuse: shell(prep+shlex.join(["ln","-s",prior,name]))
            else:
                call("push","-q",path,f"{remote}/{name}")
                assert shell(prep+f"sha256sum {name}").split()[0]==fingerprint, name
            manifest[name]=dict(path=str(path.relative_to(ROOT)),size=path.stat().st_size,sha256=fingerprint,
                                reused_read_only=prior if reuse else None)
        apk=HERE/"app/build/p13-test.apk"
        manifest["p13-test.apk"]=dict(path=str(apk.relative_to(ROOT)),size=apk.stat().st_size,sha256=sha(apk))
        dump(out/"manifest.json",manifest)
        chmod=["p13-worker"]+([] if manifest["p0-cli"]["reused_read_only"] else ["p0-cli"])
        shell(prep+shlex.join(["chmod","700",*chmod]))
        for local,name in ((ROOT/"waveopt/inputs/d26","short"),(EXPS/"p6-p11/p11/device-abccba/fixture","long")):
            call("push","-q",local,f"{remote}/")
            shell(prep+shlex.join(["mv",local.name,name]))
            log=shell(prep+f"env LD_LIBRARY_PATH=. KOKORA_VOICE=voice.bin KOKORA_USE_ORT=verified.onnx taskset f0 ./p0-cli smart {name} {name}-reference.f32 1 0 4")
            (out/f"{name}-reference.log").write_text(log,encoding="utf-8")
            call("pull","-q",f"{remote}/{name}-reference.f32",out/f"{name}-reference.f32")
            pcm=pcm16((out/f"{name}-reference.f32").read_bytes())
            asset=(HERE/f"app/build/assets/{name}.pcm16").read_bytes()
            assert pcm==asset,(name,"P0 reference differs from tested APK asset")
            (out/f"{name}-reference.pcm16").write_bytes(pcm)
        if a.temporary_media_volume is not None and original!=a.temporary_media_volume:
            restore=True
            shell(f"cmd media_session volume --stream 3 --set {a.temporary_media_volume}")
            assert volume()==a.temporary_media_volume
        arms=defaultdict(list)
        for i in range(1 if a.smoke else a.pairs):
            fixtures=("short","long") if i%2==0 else ("long","short")
            for fixture in fixtures:
                tag=f"pair-{i:02}-{fixture}"
                temp=int(shell("cat /sys/class/power_supply/battery/temp").strip())/10
                rows=one_pair(out,tag,fixture,False,adb,remote,shell,log_command)
                for x in rows:
                    x["pair"]=i; x["battery_temp_c"]=temp
                    arms[f"{fixture}_{x['lifecycle']}"].append(x)
                dump(out/"samples.json",arms)
            print(f"{i+1} pairs per length complete",flush=True)
        # Fallback is a separate compatibility check, not a formal performance sample.
        if a.smoke:
            rows=one_pair(out,"fallback-short","short",True,adb,remote,shell,log_command)
            dump(out/"fallback.json",rows)
        data={name:summarize(rows) for name,rows in arms.items()}
        dump(out/"summary.json",data)
        for label in data:
            fixture,lifecycle=label.split("_")
            raw=call("exec-out","run-as",APP,"cat",f"files/{fixture}-{lifecycle}.pcm16",binary=True)
            assert raw==(out/f"{fixture}-reference.pcm16").read_bytes()
            (out/f"{label}.pcm16").write_bytes(raw)
            with wave.open(str(out/f"{label}.wav"),"wb") as f:
                f.setparams((1,2,24000,0,"NONE","not compressed"))
                f.writeframes(raw)
    finally:
        try:
            if restore:
                current=volume()
                if current==a.temporary_media_volume:
                    shell(f"cmd media_session volume --stream 3 --set {original}")
                    assert volume()==original
                else:
                    print(f"Volume changed during the run to {current}; not overwriting that change.",flush=True)
        finally:
            shell(shlex.join(["rm","-r","--",remote])+f" && test ! -e {remote}")


if __name__=="__main__":
    main()
