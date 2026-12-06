"""Alternate CPU and Neuron conditions on the same Android process affinity/ORT options."""
import argparse
import json
import shlex
import subprocess
from pathlib import Path
import numpy as np

def shell(script):
    return subprocess.run(["adb","shell",script],capture_output=True,encoding="utf-8",check=True).stdout

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("remote");p.add_argument("dest",type=Path);p.add_argument("--fixture",default="fixture")
    p.add_argument("--modes",nargs="+",default=["cpu","late","vocoder","both"])
    p.add_argument("--runs",type=int,default=5)
    a=p.parse_args(); dest=a.dest; dest.mkdir(exist_ok=True,parents=True)
    batches={k:[] for k in a.modes}; runs=[]
    for ix,mode in enumerate([*a.modes,*reversed(a.modes)]):
        args=["./kokora",mode,a.fixture,mode+".f32",str(a.runs),"2","4"]
        bat=shell("dumpsys battery | grep temperature").strip()
        text=shell("cd "+shlex.quote(a.remote)+" && LD_LIBRARY_PATH=. taskset f0 "+shlex.join(args))
        (dest/f"{ix:02}-{mode}.jsonl").write_text(text,encoding="utf-8")
        data=[json.loads(s) for s in text.splitlines() if s.startswith("{")]
        batch=[v for v in data if v.get("iteration",-1)>=0]
        if len(batch)!=a.runs:raise RuntimeError("Incomplete benchmark")
        batches[mode]+=batch
        runs.append(dict(batch=ix,mode=mode,battery=bat,init_ms=data[0]["init_ms"]))
        print(ix,mode,[v["ms"] for v in batch],flush=True)
    summary={}
    for mode,batch in batches.items():
        subprocess.run(["adb","pull",a.remote+"/"+mode+".f32",str(dest/(mode+".f32"))],check=True,capture_output=True)
        times=[v["ms"] for v in batch]; med=float(np.median(times))
        summary[mode]=dict(n=len(times),p50_ms=med,p95_ms=float(np.percentile(times,95)),
                           samples=sorted({v["samples"] for v in batch}),rtf=med*24/batch[0]["samples"],
                           npu_runs=sorted({v["npu_runs"] for v in batch}),
                           logical_bytes=sorted({v["input_bytes"]+v["output_bytes"] for v in batch}))
    ref=np.fromfile(dest/"cpu.f32",dtype="<f4").astype("float64")
    for m,rec in summary.items():
        y=np.fromfile(dest/(m+".f32"),dtype="<f4").astype("float64")
        if len(y)==len(ref) and np.isfinite(y).all():
            err=float(np.linalg.norm(y-ref)/np.linalg.norm(ref))
            rec.update(wave_relative_l2=err,cosine=float(y@ref/(np.linalg.norm(y)*np.linalg.norm(ref))),
                       snr_db=None if err==0 else float(-20*np.log10(err)))
        rec["speedup"]=summary["cpu"]["p50_ms"]/rec["p50_ms"]
    record=dict(order=runs,conditions=summary);print(json.dumps(record,indent=2))
    (dest/"summary.json").write_text(json.dumps(record,indent=2)+"\n")
if __name__=="__main__": main()
