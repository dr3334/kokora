"""Run Kokoro on an attached MT6897 and write a 24 kHz WAV. Inputs are Kokoro phonemes."""
import argparse
import json
import re
import shlex
import subprocess
import tempfile
import wave
from pathlib import Path
import numpy as np
from package_config import ARCHIVES,SMART_PCM
from phoneme_breaks import cut_marks

ROOT=Path(__file__).resolve().parents[1]
BUILD=ROOT/"hybrid/build"
MODEL=ROOT/"models/kokoro-v1.0"
def make_inputs(phonemes, voice, speed, dest, *, smart=False):
    vocab=json.loads((MODEL/"tokenizer.json").read_text())["model"]["vocab"]
    unknown=set(phonemes)-vocab.keys()
    if unknown: raise ValueError(f"符号不在 Kokoro 词表：{sorted(unknown)}。此参数需要音素而不是原文。")
    ids=[vocab[c] for c in phonemes]
    styles=np.fromfile(voice,"<f4").reshape(-1,256)
    if not ids or (not smart and (len(ids)>510 or len(ids)>=len(styles))):raise ValueError("音素需为 1..510 个且有对应音色行")
    if not np.isfinite(speed) or speed<=0: raise ValueError("speed must be finite and positive")
    dest.mkdir(exist_ok=True,parents=True)
    if smart:
        np.array(ids,"<i8").tofile(dest/"input_ids.bin")
        cut_marks(phonemes).tofile(dest/"cuts.bin")
    else:
        np.array([0,*ids,0],"<i8").tofile(dest/"input_ids.bin")
        styles[len(ids)].astype("<f4").tofile(dest/"style.bin")
    np.array([speed],"<f4").tofile(dest/"speed.bin")

def write_wav(path,raw):
    y=np.fromfile(raw,"<f4")
    if not y.size or not np.isfinite(y).all():raise ValueError("设备返回无效波形")
    path.parent.mkdir(exist_ok=True,parents=True)
    with wave.open(str(path),"wb") as w:
        w.setparams((1,2,24000,0,"NONE","not compressed"))
        w.writeframes(np.rint(np.clip(y,-1,1)*32767).astype("<i2").tobytes())
    return y.size

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode",choices=["cpu","vocoder","both","bucket","smart"],default="smart")
    p.add_argument("--phonemes",action="append",help="可重复；多句在同一设备进程合成")
    p.add_argument("--voice",type=Path,default=MODEL/"voices/af_heart.bin")
    p.add_argument("--speed",type=float,default=1.)
    p.add_argument("--output",type=Path,default=Path("kokoro.wav"))
    p.add_argument("--runs",type=int,default=1); p.add_argument("--warmup",type=int,default=0)
    p.add_argument("--serial",help="adb serial (required if more than one device is online)")
    p.add_argument("--install",action="store_true",help="部署/更新此模式；之后可复用")
    p.add_argument("--segments-dir",type=Path,help="另存每个不超过 5 秒的原始分段与音素边界清单（smart）")
    a=p.parse_args()
    if a.segments_dir and a.mode!="smart": p.error("--segments-dir 需要 --mode smart")
    phrases=a.phonemes or ["həlˈoʊ wˈɜɹld."]
    if len(phrases)>1 and a.output.suffix:
        p.error("多句合成请用 --output 指定目录，输出 001.wav、002.wav 等")
    adb=["adb"]+(["-s",a.serial] if a.serial else [])
    def call(*cmd):return subprocess.check_output(adb+list(cmd),encoding="utf-8").strip()
    serial=call("get-serialno")
    if call("shell","getprop ro.board.platform").lower()!="mt6897":
        raise SystemExit("此部署包仅针对 MT6897；不向其他平台部署。")
    state=BUILD/("deployment-smart.json" if a.mode=="smart" else "deployment.json")
    if a.install:
        files={"kokora":BUILD/"kokora","libonnxruntime.so":BUILD/"jni/arm64-v8a/libonnxruntime.so"}
        if a.mode=="cpu": files["cpu.onnx"]=MODEL/"onnx/model.onnx"
        if a.mode in ("vocoder","both"):
            files.update({"vocoder.onnx":BUILD/"vocoder.onnx","vocoder.dla":ROOT/"vocoder/fused-fold/late.dla"})
        if a.mode=="both":
            files.update({"both.onnx":BUILD/"both.onnx","encoder.dla":ROOT/"encoder/artifacts/albert_stable_l16.dla"})
        if a.mode in ("bucket","smart"):
            files[a.mode+".onnx"]=BUILD/(a.mode+".onnx")
            for cap,src in ARCHIVES.items():
                files[f"generator_{cap}.dla"]=(ROOT/SMART_PCM[cap] if a.mode=="smart" and cap in SMART_PCM
                                               else ROOT/"vocoder"/src/"late.dla")
        for f in files.values():
            if not f.is_file():raise SystemExit(f"缺少部署文件：{f}")
        prior=json.loads(state.read_text()) if state.is_file() else {}
        remote=prior.get("remote","")
        if (prior.get("serial")!=serial or prior.get("mode")!=a.mode or
            not re.fullmatch(r"/data/local/tmp/kokora\.demo\.[A-Za-z0-9]+",remote) or
            subprocess.run(adb+["shell","test","-d",remote]).returncode):
            remote=call("shell","mktemp -d /data/local/tmp/kokora.demo.XXXXXX")
        for name,path in files.items():call("push","--sync",str(path),remote+"/"+name)
        call("shell","chmod +x "+shlex.quote(remote+"/kokora"))
        state.write_text(json.dumps(dict(remote=remote,serial=serial,mode=a.mode)))
    if not state.is_file():raise SystemExit("先用 --install 部署，或按 README 生成部署包。")
    d=json.loads(state.read_text())
    if (d["serial"],d["mode"])!=(serial,a.mode):raise SystemExit("设备或模式已改变，请加 --install 重新部署。")
    remote=d["remote"]
    with tempfile.TemporaryDirectory() as tmp:
        tmp=Path(tmp)
        for i,ph in enumerate(phrases): make_inputs(ph,a.voice,a.speed,tmp/f"in{i}",smart=a.mode=="smart")
        # Per-request work dir avoids input/output collisions between clients.
        job=call("shell","mktemp -d "+shlex.quote(remote+"/job.XXXXXX"))
        dirs=[job+f"/in{i}" for i in range(len(phrases))]
        outs=[job+f"/{i}.f32" for i in range(len(phrases))]
        extra=[]
        try:
            settings="LD_LIBRARY_PATH=."
            if a.mode=="smart":
                remote_voice=job+"/voice.bin";extra.append(remote_voice)
                call("push",str(a.voice),remote_voice)
                settings+=" KOKORA_VOICE="+shlex.quote(remote_voice)
                if a.segments_dir: settings+=" KOKORA_EXPORT_PARTS=1"
            for i in range(len(phrases)): call("push",str(tmp/f"in{i}"),job+"/")
            manifest=tmp/"jobs.tsv"
            manifest.write_bytes("".join(f"{di}\t{out}\n" for di,out in zip(dirs,outs)).encode())
            call("push",str(manifest),job+"/jobs.tsv")
            cmd=shlex.join(["./kokora",a.mode,"@"+job+"/jobs.tsv","-",str(a.runs),str(a.warmup),"4"])
            log=call("shell","cd "+shlex.quote(remote)+" && "+settings+" taskset f0 "+cmd)
            print(log,flush=True)
            records={}
            for line in log.splitlines():
                if line.startswith("{"):
                    item=json.loads(line)
                    if "segments" in item:records[item["job"]]=item
            if a.segments_dir:
                for i,entry in records.items():
                    extra.extend(outs[i]+f".{j}.f32" for j in range(len(entry["segments"])))
            for i,out in enumerate(outs):
                call("pull",out,str(tmp/"out.f32"))
                path=a.output if len(outs)==1 else a.output/f"{i+1:03}.wav"
                n=write_wav(path,tmp/"out.f32")
                print(f"{path.resolve()}  ({n/24000:.3f} s)")
                if a.segments_dir:
                    entry=records[i]
                    dest=a.segments_dir/f"utterance-{i+1:03}"
                    for j,seg in enumerate(entry["segments"]):
                        call("pull",out+f".{j}.f32",str(tmp/"part.f32"))
                        fname=f"{j+1:03}.wav";write_wav(dest/fname,tmp/"part.f32")
                        seg.update(file=fname,phonemes=phrases[i][seg["begin"]:seg["end"]])
                    (dest/"segments.json").write_text(json.dumps(entry,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
        finally:
            # Remove only known per-request files, not a remote directory tree.
            names=["input_ids.bin","cuts.bin" if a.mode=="smart" else "style.bin","speed.bin"]
            files=[di+"/"+v for di in dirs for v in names]+outs+extra+[job+"/jobs.tsv"]
            subprocess.run(adb+["shell",shlex.join(["rm","-f",*files])+"; "+shlex.join(["rmdir",*dirs,job])],check=False)
if __name__=="__main__": main()

