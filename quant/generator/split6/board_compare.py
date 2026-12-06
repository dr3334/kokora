"""Six Android whole-wave checks; same-ABI paired complete latency on the d65 fixture."""
import json,subprocess,re
from pathlib import Path
import numpy as np
H=Path(__file__).resolve().parent
Q=H.parent;ROOT=Q.parents[1]
def adb(*args):
    p=subprocess.run(["adb",*map(str,args)],capture_output=True,encoding="utf-8")
    if p.returncode: raise RuntimeError(p.stderr+p.stdout)
    return p.stdout.strip()
def shell(cmd):return adb("shell",cmd)
def js(log):return [json.loads(s) for s in log.splitlines() if s.startswith("{")]
def main():
    assert json.loads((H/"selection.json").read_text())["candidate"]=="fc_noise0"
    old=(Q/"phone/remote.txt").read_text().strip(); assert re.fullmatch(r"/data/local/tmp/kokoro\.quantgen\.[A-Za-z0-9]+",old)
    rem=shell("mktemp -d /data/local/tmp/kokoro.split6.XXXXXX")
    assert re.fullmatch(r"/data/local/tmp/kokoro\.split6\.[A-Za-z0-9]+",rem)
    (H/"remote.txt").write_text(rem)
    shell(f"cd {rem} && mkdir inputs cpu base candidate")
    def stage(rel,src,known=None):
        # A hard link in this unique workspace avoids duplicate immutable weights;
        # fall back to the explicit workstation artifact if no old staging exists.
        if known and shell(f"if test -f {known}; then ls -ln {known} | awk '{{print $5}}'; fi")==str(src.stat().st_size):
            shell(f"ln {known} {rem}/{rel}")
        else: adb("push",src,f"{rem}/{rel}")
    old_pcm=(ROOT/"waveopt/b65/remote.txt").read_text().strip()
    assert re.fullmatch(r"/data/local/tmp/kokora\.wave\.[A-Za-z0-9]+",old_pcm)
    stage("kokora",ROOT/"hybrid/build/kokora")
    stage("libonnxruntime.so",ROOT/"hybrid/build/jni/arm64-v8a/libonnxruntime.so",old+"/libonnxruntime.so")
    stage("cpu/cpu.onnx",ROOT/"models/kokoro-v1.0/onnx/model.onnx",old+"/cpu.onnx")
    stage("bucket.onnx",ROOT/"waveopt/b65/bucket.onnx",old_pcm+"/bucket.onnx")
    stage("base/generator_65.dla",ROOT/"waveopt/release65/wave.dla")
    stage("candidate/generator_65.dla",Q/"fc_noise0_pcm/wave.dla")
    shell(f"cd {rem} && chmod 755 kokora && ln -s ../bucket.onnx base/bucket.onnx && ln -s ../bucket.onnx candidate/bucket.onnx")
    cases={}
    for rec in json.loads((Q/"corpus/manifest.json").read_text(encoding="utf-8")):
        if rec["split"]=="test":cases[rec["id"]]=rec
    for rec in json.loads((H/"fresh.json").read_text(encoding="utf-8")):cases[rec["case"]]=rec
    inp=H/"inputs";inp.mkdir(exist_ok=True)
    for key in cases:
        dest=inp/key;dest.mkdir(exist_ok=True)
        src=(Q/"corpus" if key.startswith("test") else H)/key
        for fn in ("input_ids.bin","style.bin","speed.bin"):(dest/fn).write_bytes((src/fn).read_bytes())
        adb("push",dest,f"{rem}/inputs/")
    def run(mode,case,out,r,w):
        m="cpu" if mode=="cpu" else "bucket"
        return shell(f"cd {rem}/{mode} && LD_LIBRARY_PATH=.. taskset f0 ../kokora {m} {case} {out} {r} {w} 4")
    for mode in ("cpu","base","candidate"):
        folder=H/mode;folder.mkdir(exist_ok=True)
        jobs="".join(f"{rem}/inputs/{c}\t{rem}/{mode}/{c}.f32\n" for c in cases)
        (folder/"jobs.tsv").write_bytes(jobs.encode())
        adb("push",folder/"jobs.tsv",f"{rem}/{mode}/jobs.tsv")
        data=run(mode,"@jobs.tsv","-",1,0)
        (folder/"quality.jsonl").write_text(data+"\n")
        rows=[x for x in js(data) if x.get("iteration")==0]
        assert len(rows)==len(cases)
        for (c,rec),v in zip(cases.items(),rows):
            assert v["samples"]==rec["d"]*600
            assert v["npu_runs"]==(mode!="cpu")
            if mode!="cpu":assert v["output_bytes"]==156000 and v["last_archive"]=="generator_65.dla"
            adb("pull",f"{rem}/{mode}/{c}.f32",folder/(c+".f32"))
        print("quality",mode,flush=True)
    data={"base":[],"candidate":[]}
    for j,mode in enumerate(["base","candidate","candidate","base","candidate","base","base","candidate"]):
        log=run(mode,"../inputs/test0","timed_out.f32",4,2)
        (H/f"{j:02}-{mode}.jsonl").write_text(log+"\n")
        batch=[v for v in js(log) if v.get("iteration",-1)>=0]
        assert len(batch)==4 and all(v["npu_runs"]==1 and v["output_bytes"]==156000 for v in batch)
        data[mode].extend(batch);print("timed",j,mode,flush=True)
    result={"host":adb("get-serialno"),"conditions":{}}
    for mode,rows in data.items():
        quality={}
        for cid,rec in cases.items():
            ref=np.fromfile(H/"cpu"/(cid+".f32"),"<f4").astype(float);y=np.fromfile(H/mode/(cid+".f32"),"<f4").astype(float)
            assert y.size==ref.size and y.size==rec["d"]*600 and np.isfinite(y).all()
            rel=np.linalg.norm(y-ref)/np.linalg.norm(ref)
            quality[cid]=dict(samples=int(y.size),voice=rec["voice"],snr_db=float(-20*np.log10(rel)),relative_l2=float(rel),finite=True)
        times=[r["ms"] for r in rows]
        result["conditions"][mode]=dict(n=len(rows),p50_ms=float(np.median(times)),p95_ms=float(np.percentile(times,95)),
                    npu_p50_ms=float(np.median([r["npu_ms"] for r in rows])),quality=quality)
    base,cand=result["conditions"].values()
    result["p50_gain_pct"]=(1-cand["p50_ms"]/base["p50_ms"])*100
    result["gates"]={"six_snr_ge35":all(r["snr_db"]>=35 for r in cand["quality"].values()),
        "p50_gain_ge3pct":result["p50_gain_pct"]>=3,"p95_no_regression":cand["p95_ms"]<=base["p95_ms"]}
    (H/"result.json").write_text(json.dumps(result,indent=2));print(result,flush=True)
if __name__=="__main__":main()
