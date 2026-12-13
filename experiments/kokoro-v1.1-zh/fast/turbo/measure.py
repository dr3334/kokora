"""Paired end-to-end measurements with a real pipe and the existing Titan CPU references."""
import argparse
import json
from pathlib import Path
import re
import subprocess
import sys
from threading import Event, Thread
import time

import numpy as np
import cooling

HERE = Path(__file__).resolve().parent
FAST = HERE.parent
sys.path.insert(0,str(FAST))
from bench import CASES, VOICES, Device, compare, dump, pcm16, quant, reference, sound
from stage import profile, stage_path
from samples import EXTRA, WORK, LEAD, FIXED, READ, NARRATED, policy, source_case

FIVE = (32,65,128,160,200)
SEVEN = (32,65,100,116,128,160,200)
DOZEN = (32,48,65,80,100,116,128,144,160,176,192,200)
NARRATION = (*DOZEN,216,240)
LENGTH = "zf_001-800"
MORE = {f"{v}-{k}": (v,k) for v in ("zf_001","zm_010") for k in ("tea","rain")}


def get_case(name):
    if name==LENGTH:
        row=json.loads((FAST/"long800/cpu.log").read_text().splitlines()[-1])
        path=FAST/"build/long800/cpu.f32"
        voice="zf_001"
    elif source_case(name) in EXTRA:
        voice,_=EXTRA[source_case(name)]
        row=json.loads((HERE/"reference"/(name+".json")).read_text())
        path=WORK/(name+".f32")
    elif name in MORE:
        voice,kind=MORE[name]
        root=FAST/"titan"/("female" if voice=="zf_001" else "holdout")
        row=json.loads((root/"results.json").read_text(encoding="utf-8"))[kind]["cpu"]
        path=root/kind/f"{kind}.f32"
    else:
        return (CASES.get(name) or VOICES[name])["voice"],*reference(name)
    return voice,np.fromfile(path,"<f4"),spans(row["segments"])


def spans(parts):
    return [[p[k] for k in ("begin","end","frames")] for p in parts]


def timing(rows):
    cold=[r for r in rows if not r["i"]]
    hot=[r for r in rows if r["i"]]
    out={"cold_n":len(cold),"hot_n":len(hot),
         "peak_rss_kib":max(r["rss_kib"] for r in rows),
         "temp_c":[min(r["temp"][0] for r in rows),max(r["temp"][1] for r in rows)],
         "parts":[[p["frames"],p["archive"]] for p in cold[0]["parts"]]}
    for key in ("session_ms","ready_ms","main_first_ms","main_last_ms"):
        out[key]=quant([r[key] for r in cold])
    out["first_dla_ms"]=quant([r["parts"][0]["load_ms"] for r in cold])
    if all(r.get("preload_ms",0)>0 for r in cold):
        out["library_ms"]=quant([r["preload_ms"] for r in cold])
    out["cold_rtf"]=quant([24*r["main_last_ms"]/r["samples"] for r in cold])
    if hot:
        for key in ("first_ms","last_ms","npu_ms","first_features_ms"):
            if key in hot[0] and hot[0][key]>0:
                out[key]=quant([r[key] for r in hot])
        out["rtf"]=quant([24*r["last_ms"]/r["samples"] for r in hot])
    return out


def validate(row,cuts,caps,exact=()):
    if spans(row["parts"])!=cuts or row["samples"]!=600*sum(c[2] for c in cuts):
        raise ValueError(f"CPU coverage changed: {row}")
    last=0
    for p in row["parts"]:
        frames=p["frames"]
        if not 1<=frames<=caps[-1]:
            raise ValueError(f"Invalid segment duration: {p}")
        cap=next(c for c in caps if frames<=c)
        name=f"full_{frames}.dla" if frames in exact else f"generator_{cap}.dla"
        if (p["begin"]!=last or p["end"]<=last or p["run_ms"]<=0
                or p["archive"]!=name):
            raise ValueError(f"Wrong archive or incomplete input: {p}")
        last=p["end"]


def paced_run(device,command,stem,count,admit):
    """Read native reports as they arrive. Release only BETWEEN complete requests."""
    args=[*device.adb,"shell","-T",command]
    with (device.out/"commands.jsonl").open("a",encoding="utf-8") as log:
        log.write(json.dumps(args)+"\n")
    path=device.out/f"{stem}.log"
    gates=0
    # Keep stdin binary: Windows text mode would turn LF into CRLF, leaving
    # a trailing CR in the line read by Android std::getline on adb shell -T.
    with subprocess.Popen(args,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.STDOUT) as proc:
        with path.open("w",encoding="utf-8") as log:
            for raw in proc.stdout:
                line=raw.decode("utf-8",errors="replace").rstrip("\r\n")+"\n"
                log.write(line)
                if line.strip()=="#next":
                    gates+=1
                    log.flush()
                    admit()
                    proc.stdin.write(b"go\n")
                    proc.stdin.flush()
    if proc.returncode or gates!=count-1:
        raise RuntimeError(f"Expected {count-1} admissions, received {gates}. Check {path}")
    return path.read_text(encoding="utf-8")


def busy(device,exclude):
    query="taskset 0f pidof "+" ".join(exclude)+" || true"
    return bool(exclude and device.shell(query)[0].strip())


def admit_job(device,stem,exclude):
    while True:
        while busy(device,exclude):
            time.sleep(2)
        cooling.admit(device,stem)
        if not busy(device,exclude):
            return


def isolated(device,command,stem,exclude,steps=0):
    """Never stop an unrelated workload. Discard an overlapped process as a unit."""
    for attempt in range(6):
        admit_job(device,stem,exclude)
        finished,collision,checked,resting=Event(),Event(),Event(),Event()
        def next_request():
            resting.set()
            try:
                admit_job(device,stem,exclude)
            finally:
                resting.clear()
        def observe():
            ticks=0
            while not finished.wait(1):
                if resting.is_set():
                    ticks=0
                    continue
                if busy(device,exclude):
                    collision.set()
                ticks+=1
                if not ticks%10:
                    cooling.sample(device,stem,"running")
            checked.set()
        observer=Thread(target=observe)
        observer.start()
        try:
            if steps:
                log=paced_run(device,command,stem,steps,next_request)
            else:
                log,_=device.shell(command,name=stem)
        finally:
            finished.set()
            observer.join()
        if not checked.is_set():
            raise RuntimeError("Process observation failed")
        cooling.sample(device,stem,"after")
        if not collision.is_set() and not busy(device,exclude):
            return log
        (device.out/(stem+".log")).rename(device.out/f"{stem}.overlap{attempt}.log")
        print("Concurrent load, retaining log but excluding run:",stem,flush=True)
    raise RuntimeError("Device busy: pause other measurements before retrying")


def run(device,name,arm,pair,count,exe,case,caps,remote_stem,exclude=(),exact=(),ahead=None,pace=False):
    voice,ref,cuts=case
    if arm=="base":
        mode,folder,expected="optimized.ort","base",(32,65,128,200)
    elif arm=="current":
        mode,folder,expected="pipe",profile(voice),FIVE
    else:
        mode,folder,expected="pipe",arm,caps
    stem=f"{name}-{arm}"
    temp="cat /sys/class/power_supply/battery/temp"
    source=source_case(name)
    env=policy(name)+" " if name!=source or name in NARRATED else ""
    if ahead is not None:
        env+=f"KOKORO_AHEAD={ahead:d} "
    if pace:
        env+="KOKORO_BENCH_STEP=1 "
    command=(f"cd {device.remote}/{folder} || exit 1; {temp}; "
             f"LD_LIBRARY_PATH=.. {env}taskset f0 ../{exe} {mode} ../{source} {remote_stem} {count} "
             f"|| exit 1; {temp}")
    log=isolated(device,command,f"{stem}-{pair}",exclude,count if pace else 0)
    lines=log.strip().splitlines()
    temps=sorted(int(lines[j])/10 for j in (0,-1))
    rows=[json.loads(s) for s in lines if s.startswith("{")]
    if [r["i"] for r in rows]!=list(range(count)):
        raise ValueError(log)
    for row in rows:
        validate(row,cuts,expected,exact)
        row.update(temp=temps,pair=pair,arm=arm)
    for ext in ("f32","pcm16"):
        path=device.out/f"{stem}.{ext}"
        old=path.read_bytes() if path.exists() else None
        device.call("pull",remote_stem+"."+ext,path)
        if old is not None and path.read_bytes()!=old:
            raise ValueError(f"Cross-process drift: {stem}.{ext}")
    y=np.fromfile(device.out/f"{stem}.f32","<f4")
    if pcm16(y).tobytes()!=(device.out/f"{stem}.pcm16").read_bytes():
        raise ValueError("PCM mismatch")
    quality=compare(ref,y,[c[2] for c in cuts])
    if quality["passes"]:
        sound(device.out/f"{stem}.wav",y)
    snrs=[p["snr_db"] for p in quality["parts"] if p["snr_db"] is not None]
    print(name,pair,arm,round(rows[0]["main_first_ms"]),round(rows[-1]["last_ms"]),
          round(rows[-1]["npu_ms"]),round(min(snrs),2) if snrs else "exact",quality["passes"],flush=True)
    return rows,quality


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage")
    p.add_argument("out",type=Path)
    p.add_argument("--exe",default="stream")
    p.add_argument("--arms",nargs="+",default=["base","current","turbo"])
    p.add_argument("--caps",type=int,nargs="+",default=DOZEN)
    p.add_argument("--seven",nargs="+",default=[],help="Control arms using the seven-capacity selector")
    p.add_argument("--dozen",nargs="+",default=[],help="Control arms using the original twelve capacities")
    p.add_argument("--exact",type=int,nargs="+",default=[],help="Exact durations for the last (candidate) arm")
    p.add_argument("--lookahead",type=int,choices=range(1,9),help="Queued segments in the last arm, for a scheduler ablation")
    p.add_argument("--pace",action="store_true",help="Wait for HAL cooling between repeated long requests")
    p.add_argument("--exclude-process",nargs="+",default=[],help="Avoid concurrent Android benchmarks")
    p.add_argument("--cases",nargs="+",choices=[*CASES,*VOICES,*MORE,*EXTRA,LENGTH,LEAD,READ],default=list(CASES))
    p.add_argument("--voices",action="store_true")
    p.add_argument("--pairs",type=int,default=4)
    p.add_argument("--requests",type=int,default=3)
    a=p.parse_args()
    if set(NARRATED).intersection(a.cases) and (tuple(a.caps)!=NARRATION or {"base","current"}.intersection(a.arms)):
        p.error("Narration requires the extended capacity set and a compatible stage")
    if min(a.pairs,a.requests)<1 or not all(re.fullmatch("[a-z][a-z0-9_-]*",s) for s in [*a.arms,a.exe]):
        p.error("Invalid measurement parameters")
    if any(not re.fullmatch("[a-zA-Z0-9_]+",s) for s in a.exclude_process):
        p.error("Expected Android process names")
    if (len(set(a.arms))!=len(a.arms) or sorted(set(a.caps))!=list(a.caps) or
            (a.caps[-1]!=200 and tuple(a.caps)!=NARRATION)):
        p.error("Expected unique arms, capacities ending at 200, or the narration set")
    if a.exact and (sorted(set(a.exact))!=a.exact or a.exact[0]<1 or a.exact[-1]>200
                    or a.arms[-1] in ("current","base",*a.seven,*a.dozen)):
        p.error("--exact expects increasing durations in 1..200 and a candidate as the last arm")
    a.out.mkdir(exist_ok=False,parents=True)
    d=Device(None,a.out)
    d.remote=stage_path(a.stage)
    identity=d.shell("getprop ro.product.model; getprop ro.board.platform; getprop ro.build.fingerprint; "
                     "ls -l /vendor/lib64/libneuron_runtime.7.so",name="device")[0]
    if identity.splitlines()[:2]!=["Titan 1","mt6897"]:
        raise ValueError(identity)
    scratch=d.shell(f"mktemp -d {d.remote}/measure.XXXXXX")[0].strip()
    if not re.fullmatch(re.escape(d.remote)+r"/measure\.[a-zA-Z0-9]{6}",scratch):
        raise ValueError(scratch)
    results={}
    passed=True
    for j,name in enumerate(VOICES if a.voices else a.cases):
        case=get_case(name)
        samples={s:[] for s in a.arms}
        quality={}
        for i in range(a.pairs):
            offset=(i//2+j)%len(a.arms)
            order=a.arms[offset:]+a.arms[:offset]
            if i%2: order.reverse()
            for arm in order:
                caps=SEVEN if arm in a.seven else DOZEN if arm in a.dozen else a.caps
                exact=a.exact if arm==a.arms[-1] else ()
                depth=a.lookahead if arm==a.arms[-1] else None
                rows,q=run(d,name,arm,i,a.requests,a.exe,case,caps,scratch+"/take",a.exclude_process,exact,depth,a.pace)
                samples[arm].extend(rows)
                quality[arm]=q
                passed=passed and q["passes"]
        stats={key:timing(rows) for key,rows in samples.items()}
        speed={}
        for key in a.arms[:-1]:
            speed[key]={k:v["p50"]/stats[a.arms[-1]][k]["p50"] for k,v in stats[key].items()
                        if isinstance(v,dict) and k in stats[a.arms[-1]]}
        results[name]=dict(summary=stats,quality=quality,speedup_vs=speed)
        dump(a.out/"results.json",results)
    # This temporary directory was allocated above and contains only our two
    # pulled buffers. Any diagnostic from an aborted measurement is retained.
    d.shell(f"cd {scratch} && rm take.pcm16 take.f32 && rmdir {scratch}")
    if not passed:
        raise SystemExit("One or more CPU waveform comparisons failed")


if __name__=="__main__":
    main()
