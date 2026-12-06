"""Report final same-device A/B measurements and the exact five-second boundary."""
import json
from pathlib import Path
import numpy as np

here=Path(__file__).resolve().parent
rows=[]
for d,arm,cap in [(26,"final26-abba",32),(65,"final65-abba",65),(92,"final92-abba",128),(146,"auto146-abba",200)]:
    m=json.loads((here/arm/"summary.json").read_text())["conditions"]
    a,b=m["cpu"],m["bucket"]
    if a["samples"]!=[600*d] or b["samples"]!=a["samples"] or b["npu_runs"]!=[1]:
        raise RuntimeError(f"Wrong route or duration: {arm}")
    if b.get("cosine",0)<0.999 or b.get("snr_db",0)<35:
        raise RuntimeError("Output differs from same-device CPU: "+arm)
    rows.append(dict(d=d,capacity=cap,seconds=d/40,cpu_ms=a["p50_ms"],mixed_ms=b["p50_ms"],
                     speedup=b["speedup"],mixed_p95_ms=b["p95_ms"],snr_db=b["snr_db"],
                     logical_bytes=b["logical_bytes"][0],source=arm+"/summary.json"))
edges=[]
for d in (200,201):
    c,b=[np.fromfile(here/f"{mode}-edge{d}.f32","<f4").astype(np.float64) for mode in ("cpu","bucket")]
    log=[json.loads(line) for line in (here/f"bucket-edge{d}.jsonl").read_text().splitlines()][-1]
    if len(c)!=600*d or len(b)!=len(c) or log["npu_runs"]!=int(d==200):raise RuntimeError("Boundary failure")
    e=np.linalg.norm(b-c)/np.linalg.norm(c)
    if not np.isfinite(e) or e>0.02 or (d==201 and not np.array_equal(b,c)):raise RuntimeError("Boundary output mismatch")
    edges.append(dict(d=d,samples=len(c),npu_runs=log["npu_runs"],relative_l2=e,bitwise_equal=bool(np.array_equal(b,c))))
output=dict(device="Titan_1 / MT6897",ort="1.24.3",rows=rows,boundaries=edges)
(here/"final.json").write_text(json.dumps(output,indent=2)+"\n")
for r in rows:print(r)
print(edges)
