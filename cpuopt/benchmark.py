"""Run the old and new STFT inside the same one-NPU-call bucket model (ABBA)."""
from pathlib import Path
import argparse
import json
import shlex
import subprocess
import numpy as np

ROOT=Path(__file__).resolve().parents[1]

def measure(serial,remote,dest,fixture,runs):
    dest.mkdir(exist_ok=True,parents=True)
    adb=["adb","-s",serial]
    def sh(cmd):
        r=subprocess.run([*adb,"shell",cmd],check=True,text=True,capture_output=True)
        return r.stdout
    raw=sh(f"cd {shlex.quote(remote)} && LD_LIBRARY_PATH=. taskset f0 ./check_cut --time")
    (dest/"cut-abba.jsonl").write_text(raw,encoding="utf8")
    q=[json.loads(v) for v in raw.splitlines() if v.startswith("{")]
    cut={mode:[v["ms"] for v in q if v.get("mode")==mode] for mode in ("original","neon")}
    trace=[]
    for i,mode in enumerate(["original","neon","neon","original"]):
        cwd=remote+("/parallel" if mode=="neon" else "")
        # Same executable, same ORT, same affinity and same original generator archive.
        exe="./kokora" if mode=="neon" else "./parallel/kokora"
        outfile=remote+"/abba-"+mode+".f32"
        txt=sh("cd "+shlex.quote(cwd)+" && LD_LIBRARY_PATH=. taskset f0 "+shlex.join(
            [exe,"bucket",remote+"/"+fixture,outfile,str(runs),"2","4"]))
        (dest/f"{i}-{mode}.jsonl").write_text(txt,encoding="utf8")
        data=[json.loads(line) for line in txt.splitlines() if line.startswith("{")]
        rows=[v for v in data if v.get("iteration",-1)>=0]
        if len(rows)!=runs or any(v['npu_runs']!=1 for v in rows):raise RuntimeError("incomplete inference")
        trace.extend(dict(mode=mode,**v) for v in rows)
        print(i,mode,[v["ms"] for v in rows],flush=True)
    refs=[]
    summary={}
    for mode in ("original","neon"):
        f=dest/(mode+".f32"); subprocess.run([*adb,"pull",remote+"/abba-"+mode+".f32",str(f)],capture_output=True,check=True)
        refs.append(np.fromfile(f,"<f4"))
        rows=[v for v in trace if v["mode"]==mode]
        times=[v["ms"] for v in rows]
        summary[mode]=dict(n=len(times),p50_ms=np.median(times),p95_ms=np.percentile(times,95),
            non_neuron_p50_ms=np.median([v["ms"]-v["npu_ms"] for v in rows]),
            stft_cut_p50_ms=np.median(cut[mode]),stft_cut_p95_ms=np.percentile(cut[mode],95),
            stft_cut_n=len(cut[mode]))
    if not all(np.isfinite(a).all() for a in refs):raise RuntimeError("invalid audio")
    summary["samples"]=len(refs[0]); summary["bitwise_equal"]=refs[0].tobytes()==refs[1].tobytes()
    (dest/"summary.json").write_text(json.dumps(summary,indent=2)+"\n",encoding="utf8")
    print(json.dumps(summary,indent=2))
    if not summary["bitwise_equal"]:raise ValueError("STFT replacement changed waveform")

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__); p.add_argument("--serial",required=True)
    p.add_argument("--remote",required=True);p.add_argument("--dest",type=Path,default=ROOT/"cpuopt/observed/abba")
    p.add_argument("--fixture",default="fixture");p.add_argument("--runs",type=int,default=4)
    a=p.parse_args();measure(a.serial,a.remote,a.dest,a.fixture,a.runs)
