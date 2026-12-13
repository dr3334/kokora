"""Compile additional plans from the same seven-input source, without changing the graph."""
import argparse
import json
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from archives import compile_dla, FLAGS

PLANS={
    "l1":FLAGS,
    "o3":[*FLAGS,"--opt=3"],
    "bw":[*FLAGS,"--opt-bw"],
    "bw3":[*FLAGS,"--opt-bw","--opt=3"],
    "planned":[*[f for f in FLAGS if f!="--fast-planner"],"--opt-bw"],
    "pipe":[*FLAGS,"--opt-bw","--mdla-auto-pipeline=1"],
    "affine":[*FLAGS,"--opt-bw","--fuse-mul-add"],
    "weight":[*FLAGS,"--opt-bw","--mdla-wt-to-l1"],
    "broadcast":[*FLAGS,"--opt-bw","--broadcast-act-wgt","--broadcast-flow-distance=63",
                 "--mdla-multicore-barrier"],
    "dilated":[*FLAGS,"--opt-bw","--use-sw-dilated-conv"],
    "footprint":[*FLAGS,"--opt-bw","--opt-footprint"],
    "ndf":[("--gno=NDF,SMP" if s=="--gno=SMP" else s) for s in FLAGS],
    "bmp":[("--gno=SMP,BMP" if s=="--gno=SMP" else s) for s in FLAGS],
    "fuse":[*[f for f in FLAGS if not f.startswith("--l1-")],"--opt-aggressive"],
    "basic":[*[f for f in FLAGS if not f.startswith("--l1-")],"--basic-tiling"],
    "order":[*[f for f in FLAGS if not f.startswith("--l1-")],"--stable-linearize"],
}
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("plan",choices=PLANS)
    p.add_argument("caps",nargs="+",type=int)
    p.add_argument("--source",default="ports")
    a=p.parse_args()
    src=(HERE/"build"/a.source).resolve()
    if src.parent!=HERE/"build": p.error("Supply a source directory name")
    out=src.with_name(src.name+"-"+a.plan)
    out.mkdir(exist_ok=True)
    for cap in a.caps:
        dest=out/f"generator_{cap}.dla"
        if dest.exists(): raise FileExistsError(dest)
        graph=src/f"generator_{cap}.tflite"
        flags=PLANS[a.plan]
        dest.with_suffix(".json").write_text(json.dumps(dict(cap=cap,source=str(graph),flags=flags),indent=2)+"\n")
        compile_dla(graph,dest,flags)
        print(dest,dest.stat().st_size,flush=True)
