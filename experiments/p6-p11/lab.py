"""Serial device harness for P6/P7/P10. Device paths outside the lab are read only."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import re
import shlex
import subprocess
import wave

import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
P0=ROOT/"experiments/p0-ort-offline-20261206"
DEP="/data/local/tmp/kokora.p0p5.V3IhLD"
VOICE=f"{DEP}/af_heart.bin"
GRAPH="smart-verified.onnx"
BOARD=("adb",)


def adb(*args, check=True, timeout=240):
    p=subprocess.run([*BOARD,*map(str,args)],capture_output=True,encoding="utf-8",errors="replace",timeout=timeout)
    if p.returncode and check:
        raise RuntimeError(f"adb exit {p.returncode}: {p.stderr}\n{p.stdout}")
    return p


def device(command, **kw):
    return adb("shell", "-T", command, **kw)


def dump(path,obj):
    path.write_text(json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False)+"\n",encoding="utf-8")


def sha(path):
    with path.open("rb") as f: return hashlib.file_digest(f,"sha256").hexdigest()


def timing(values):
    if not values: return None
    return dict(n=len(values),p50=float(np.median(values)),p95=float(np.percentile(values,95)))


def quality(path, reference):
    a=np.fromfile(path,"<f4")
    b=np.fromfile(reference,"<f4") if reference else a
    exact=a.shape==b.shape and a.tobytes()==b.tobytes()
    finite=bool(np.isfinite(a).all())
    snr=None
    if not exact and a.shape==b.shape and finite and len(a):
        dr=np.linalg.norm((a.astype(float)-b.astype(float)))
        if dr: snr=float(20*np.log10(np.linalg.norm(b.astype(float))/dr))
    if not len(a) or not finite: raise ValueError(f"Invalid waveform: {path}")
    with wave.open(str(path.with_suffix(".wav")),"wb") as w:
        w.setparams((1,2,24000,0,"NONE","not compressed"))
        w.writeframes(np.rint(np.clip(a,-1,1)*32767).astype("<i2").tobytes())
    return dict(samples=len(a),duration_s=len(a)/24000,exact=exact,snr_db=snr,
                clipped=int(np.count_nonzero(np.abs(a)>1)),peak=float(np.max(np.abs(a))))


class Lab:
    def __init__(self,path,remote):
        self.out=path
        self.out.mkdir(parents=True,exist_ok=True)
        self.remote=remote
        self.records=self.out/"commands.jsonl"

    def run(self,name,args,timeout=240,expect=True):
        invocation=shlex.join(args) if isinstance(args,list) else args
        temp="cat /sys/class/power_supply/battery/temp"
        command=f"cd {self.remote} || exit $?; echo temp_before=$({temp}); {invocation}; rc=$?; echo temp_after=$({temp}); exit $rc"
        with self.records.open("a",encoding="utf-8") as f:
            f.write(json.dumps(dict(name=name,command=command))+"\n")
        p=device(command,check=False,timeout=timeout)
        (self.out/f"{name}.log").write_text(p.stdout+p.stderr,encoding="utf-8")
        if p.returncode and expect: raise RuntimeError(f"{name}: {p.stderr[-2500:]} {p.stdout[-1500:]}")
        return p

    def pull(self,name,dest=None):
        path=self.out/(dest or name)
        adb("pull","-q",f"{self.remote}/{name}",path)
        return path

    def env(self,overrides=None,graph=GRAPH):
        return dict(LD_LIBRARY_PATH=".",KOKORA_VOICE=VOICE,KOKORA_USE_ORT=graph,**(overrides or {}))

    def command(self,case,out="out.f32",reps=1,warm=0,config=None,timing_on=False,env=None,graph=GRAPH,binary="lab"):
        cfg=dict(config or {})
        k=self.env(cfg.get("env"),graph)
        if timing_on: k["KOKORA_TIMING"]="1"
        if env: k.update(env)
        return ["/system/bin/time","-v","env",*[f"{k}={v}" for k,v in k.items()],
                "taskset",cfg.get("mask","f0"),f"./{binary}","smart",f"{DEP}/{case}",out,
                str(reps),str(warm),str(cfg.get("threads",4))]


def setup():
    props=device("getprop ro.board.platform; getprop ro.hardware; cat /sys/devices/system/cpu/cpu*/cpufreq/cpuinfo_max_freq").stdout
    if props.splitlines()[0]!="mt6897": raise ValueError(props)
    remote=device("mktemp -d /data/local/tmp/kokora.p6p11.XXXXXX").stdout.strip()
    if not re.fullmatch(r"/data/local/tmp/kokora\.p6p11\.[A-Za-z0-9]+",remote): raise ValueError(remote)
    files=["native","smart-verified.onnx","smart.onnx","libonnxruntime.so",*[f"generator_{c}.dla" for c in (32,65,128,200)]]
    device("cd "+remote+" && ln -s "+shlex.join([f"{DEP}/offline/{n}" for n in files])+ " .")
    adb("push","-q",HERE/"build/lab",f"{remote}/lab")
    device(f"chmod 700 {remote}/lab")
    manifests={}
    for name,path in {
        "offline_onnx":P0/"smart-optimized.onnx","P0_cli":P0/"kokora","probe_cli":HERE/"build/lab",
        "D32":ROOT/"vocoder/bucket32-fold/late.dla","D65":ROOT/"waveopt/release65/wave.dla",
        "D128":ROOT/"vocoder/bucket128-fold/late.dla","D200":ROOT/"vocoder/bucket200-fold-fp16io/late.dla",
        "ort_so":ROOT/"hybrid/build/jni/arm64-v8a/libonnxruntime.so"}.items():
        manifests[name]=dict(path=str(path),size=path.stat().st_size,sha256=sha(path))
    # Integrity check requested for the reference graph and matching shipped CLI.
    hashes=device(f"cd {remote} && sha256sum {GRAPH} native libonnxruntime.so generator_32.dla generator_65.dla generator_128.dla generator_200.dla").stdout
    for line,key in zip(hashes.splitlines(),("offline_onnx","P0_cli","ort_so","D32","D65","D128","D200"),strict=True):
        if line.split()[0]!=manifests[key]["sha256"]:
            raise ValueError(f"deployed baseline differs: {key}")
    dump(HERE/"baseline.json",dict(device=props.splitlines(),remote=remote,artifacts=manifests))
    print(remote,flush=True)
    return remote


def parse(p):
    rows=[json.loads(l) for l in p.stdout.splitlines() if l.startswith("{")]
    rss=[int(x) for x in re.findall(r"Max RSS \(KiB\):\s*(\d+)",p.stderr+p.stdout)]
    temperatures={k:int(v)/10 for k,v in re.findall(r"(temp_before|temp_after)=(\d+)",p.stdout)}
    init=[x for x in rows if "init_ms" in x]
    it=[x for x in rows if x.get("iteration",-1)>=0]
    return rows,init,it,rss,temperatures


def finish(it,rss,temps):
    row=dict(n=len(it),peak_rss_kib=max(rss) if rss else None,battery_temp_c=temps)
    for k in ("ms","npu_ms","init_ms","main_to_pcm_ms","write_ms","main_to_session_ms","map_ms","ipc_ms"):
        data=[r[k] for r in it if k in r]
        if data: row[k]=timing(data)
    if it and "samples" in it[0]:
        row["rtf"]=timing([r["ms"]/(1000*r["samples"]/24000) for r in it])
        row["samples"]=sorted({r["samples"] for r in it})
        row["interface_bytes"]=sorted({(r.get("input_bytes"),r.get("output_bytes")) for r in it})
        row["npu_runs"]=sorted({r.get("npu_runs") for r in it})
        row["shapes"]=[shape(r) for r in it[:1]]
    return row


def shape(row):
    out=[]
    for seg in row.get("segments",[]):
        d=seg["frames"]
        cap=next((x for x in (32,65,128,200) if x>=d),None)
        if cap is not None:
            b=120*cap+1
            out.append(dict(d=d,capacity=cap,logical_input0=[1,512,2*d],
                        physical_inputs=[[1,512,2*cap],[1,22,b],[1,128],[1,140*cap+3]],
                        output=[1,1,b-1,5] if cap==65 else [1,22,b],
                        dtype="FP16" if cap==200 else "FP32"))
    return out


def profile(lab,case,name,overrides=None,binary="lab",graph=GRAPH):
    result=lab.run(name,lab.command(case,name+".f32",1,1,timing_on=True,
                   env=dict(KOKORO_PROFILE="1",**(overrides or {})),binary=binary,graph=graph))
    rows,init,iterations,rss,temp=parse(result)
    filename=next(r["profile"] for r in rows if "profile" in r)
    if not re.fullmatch(r"profile[A-Za-z0-9_.-]+\.json",filename): raise ValueError(filename)
    return (lab.pull(filename,name+".json"),lab.pull(name+".f32"),rows)


def profiles(lab):
    got={}
    for case in ("d26","d65","d146"):
        ref=f"{case}-reference"
        prof,wav,rows=profile(lab,case,ref,binary="native")
        got[ref]=dict(profile=prof.name,audio=quality(wav,None))
        prof,wav,rows=profile(lab,case,case+"-probe")
        got[case]=dict(profile=prof.name,audio=quality(wav,lab.out/(ref+".f32")))
        if not got[case]["audio"]["exact"]: raise ValueError("instrumentation changed waveform")
    name="d65-async"
    prof,wav,rows=profile(lab,"d65",name,dict(KLAB_ASYNC="1"))
    got[name]=dict(profile=prof.name,audio=quality(wav,lab.out/"d65-reference.f32"))
    if not got[name]["audio"]["exact"]: raise ValueError("async changed waveform")
    dump(lab.out/"smoke.json",got)


def qos(lab):
    target=f"{lab.remote}/qos_probe"
    adb("push","-q",HERE/"build/qos_probe",target)
    device(f"chmod 700 {target}")
    files=[f"input{i}.f32" for i in range(4)]
    adb("push","-q",*[ROOT/"vocoder/bucket-fold"/n for n in files],lab.remote+"/")
    p=lab.run("runtime-qos",["taskset","f0","./qos_probe","generator_65.dla",*files],expect=False)
    dump(lab.out/"runtime-qos.json",dict(returncode=p.returncode,
         telemetry=[json.loads(s) for s in p.stdout.splitlines() if s.startswith("{")]))


def suite(lab,case,configs,binary="lab"):
    collected=defaultdict(list); rss=defaultdict(list); temp=defaultdict(list); waves=defaultdict(list)
    failures={}
    for batch,names in enumerate((list(configs),list(reversed(configs)))):
        for label in names:
            name=f"{case}-{batch}-{label}"
            if label in failures: continue
            config=configs[label]
            p=lab.run(name,lab.command(case,name+".f32",15,2,config,
                       graph=config.get("graph",GRAPH),binary=binary),expect=False)
            if p.returncode:
                failures[label]=dict(status="device error",samples_before_failure=len(collected[label]),log=name+".log")
                if label==next(iter(configs)): raise RuntimeError(f"base failed: {p.stderr}")
                continue
            _,_,rows,mem,t=parse(p)
            if len(rows)!=15 or len(mem)!=1 or len(t)!=2: raise ValueError(f"missing telemetry: {name}")
            collected[label]+=rows; rss[label]+=mem; temp[label].append(t)
            waves[label].append(lab.pull(name+".f32"))
            print(name,round(np.median([r["ms"] for r in rows]),2),t,flush=True)
    results=failures.copy()
    ref=waves[next(iter(configs))][0]
    for label,rows in collected.items():
        if label in failures: continue
        results[label]=dict(finish(rows,rss[label],temp[label]),config=configs[label],
                            audio=[quality(w,ref) for w in waves[label]])
    return results


def p7(lab):
    configs={
        "base":{},"intra1":dict(threads=1),"intra2":dict(threads=2),
        "intra8-all":dict(threads=8,mask="ff"),"little4":dict(mask="0f"),
        "big2":dict(threads=2,mask="c0"),"all4":dict(mask="ff"),"pin4":dict(env=dict(KLAB_AFFINITY="5;6;7")),
        "parallel2":dict(env=dict(KLAB_PARALLEL="1",KLAB_INTER="2")),
        "spin0":dict(env=dict(KLAB_SPIN="0")),"spin1":dict(env=dict(KLAB_SPIN="1")),
        "no_arena":dict(env=dict(KLAB_NO_ARENA="1")),"no_pattern":dict(env=dict(KLAB_NO_PATTERN="1")),
        "stft2":dict(env=dict(KLAB_STFT_CHUNKS="2"))}
    short=suite(lab,"d26",configs)
    dump(lab.out/"d26-summary.json",short)
    contenders=sorted([(results["ms"]["p50"],label) for label,results in short.items()
                        if label!="base" and results.get("n")==30 and all(a["exact"] for a in results["audio"])])[:2]
    selected={"base":configs["base"],"stft2":configs["stft2"]}
    selected.update((label,configs[label]) for _,label in contenders)
    long=suite(lab,"d65",selected)
    dump(lab.out/"d65-summary.json",long)
    from profile_summary import summarize
    focused={}
    for label in ("base","stft2"):
        trace,wav,_=profile(lab,"d65",label+"-stft-probe",selected[label].get("env"))
        focused[label]=summarize(json.loads(trace.read_text()))
        focused[label]["audio"]=quality(wav,lab.out/"d65-0-base.f32")
    dump(lab.out/"stft-profile.json",focused)


def main():
    global BOARD
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase",choices=("setup","p6","qos","p7","p10"))
    p.add_argument("--serial")
    a=p.parse_args()
    if a.serial: BOARD=("adb","-s",a.serial)
    if a.phase=="setup": setup(); return
    remote=json.loads((HERE/"baseline.json").read_text(encoding="utf-8"))["remote"]
    if not re.fullmatch(r"/data/local/tmp/kokora\.p6p11\.[A-Za-z0-9]+",remote): raise ValueError(remote)
    lab=Lab(HERE/("p6" if a.phase=="qos" else a.phase),remote)
    if a.phase=="p6":
        profiles(lab)
        dump(lab.out/"submit-summary.json",suite(lab,"d65",{"sync":{},"async":dict(env=dict(KLAB_ASYNC="1"))}))
    elif a.phase=="qos": qos(lab)
    elif a.phase=="p7": p7(lab)
    else:
        import p10_bench
        p10_bench.run(lab)

if __name__=="__main__":main()
