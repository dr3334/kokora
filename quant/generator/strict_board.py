"""Paired Android ORT Run: same full CPU prefix/tail and public FP32 outputs."""
import json
from pathlib import Path
import numpy as np
from board import P,HERE,adb,shell
from evaluate import quality
remote=(P/"remote.txt").read_text().strip()
import re
assert re.fullmatch(r"/data/local/tmp/kokoro\.quantgen\.[a-zA-Z0-9]+",remote)
shell(f"mkdir -p {remote}/strict_bridge")
adb("push",P/"strict.onnx",remote+"/strict_bridge/bucket.onnx")
adb("push",P/"kokora_i8",remote+"/kokora_i8")
shell(f"cd {remote} && chmod 755 kokora_i8 && ln -sf ../reciprocal-strict.dla strict_bridge/strict.dla && ln -sf base.dla bucket.dla")
out=P/"strict_whole";out.mkdir(exist_ok=True)
def run(mode,case,runs,warmup):
    if mode=="strict":
        cmd=f"cd {remote}/strict_bridge && LD_LIBRARY_PATH=.. taskset f0 ../kokora_i8 bucket ../{case} {case}.f32 {runs} {warmup} 4"
        src=f"{remote}/strict_bridge/{case}.f32"
    else:
        cmd=f"cd {remote} && LD_LIBRARY_PATH=. taskset f0 ./kokora_i8 bucket {case} {case}.base.f32 {runs} {warmup} 4"
        src=f"{remote}/{case}.base.f32"
    data=shell(cmd)
    adb("pull",src,out/(mode+"_"+case+".f32"))
    return data
quality_rec={}
for cid in ["test0","test1","test2","test3"]:
    (out/(cid+".jsonl")).write_text(run("strict",cid,1,0)+"\n")
    wave=np.fromfile(out/("strict_"+cid+".f32"),"<f4")
    gold=np.fromfile(P/"cpu"/(cid+".f32"),"<f4")
    quality_rec[cid]=dict(samples=len(wave),**quality(wave,gold))
times={}
for i,name in enumerate(("base","strict","strict","base")):
    lines=run(name,"test0",4,2)
    (out/f"{i:02}-{name}.jsonl").write_text(lines+"\n")
    times.setdefault(name,[]).extend([x for x in (json.loads(s) for s in lines.splitlines() if s.startswith("{")) if x.get("iteration",-1)>=0])
result={"strict_wave_vs_device_cpu":quality_rec,"paired":{}}
for k,v in times.items():
    result["paired"][k]={"p50":float(np.median([x["ms"] for x in v])),"p95":float(np.percentile([x["ms"] for x in v],95)),
        "n":len(v),"npu_p50":float(np.median([x["npu_ms"] for x in v])),"run_counts":list({x["npu_runs"] for x in v}),
        "logical_io":list({x["input_bytes"]+x["output_bytes"] for x in v})}
(out/"result.json").write_text(json.dumps(result,indent=2));print(result)
