"""Assemble the one-run graph from the actual compiled generator manifests."""
import argparse
import json
from pathlib import Path
import onnx
from package_config import ARCHIVES
from guard_vocoder import guard

ROOT=Path(__file__).resolve().parents[1]
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dest',type=Path,default=ROOT/'hybrid/build/bucket.onnx')
    p.add_argument('--gather-alignment',action='store_true',help='Use shared sparse alignment in both NPU and CPU paths')
    p.add_argument('--packed-io',action='store_true',help='Use reusable packed buffers for NPU branches (candidate CLI required)')
    args=p.parse_args()
    half=[]; node_list=None
    for cap,folder in ARCHIVES.items():
        d=ROOT/"vocoder"/folder
        spec=json.loads((d/"reference.json").read_text())
        nodes=json.loads((d/"onnx_nodes.json").read_text())
        if node_list is not None and nodes!=node_list:raise ValueError("Cut mismatch: "+folder)
        node_list=nodes
        big=120*cap+1
        shapes=[[1,512,2*cap],[1,22,big],[1,128],[1,140*cap+3]]
        if spec["runtime_input_shapes"]!=shapes or spec["shape_out"]!=[1,22,big] or not (d/"late.dla").stat().st_size:
            raise ValueError("Shape/archive mismatch: "+folder)
        dtype=spec.get("runtime_dtype","float32")
        if dtype=="float16":half.append(cap)
        elif dtype!="float32":raise ValueError("Unknown I/O dtype: "+dtype)
    source=ROOT/"models/kokoro-v1.0/onnx/model.onnx"
    m=guard(onnx.load(source),d,False,1,list(ARCHIVES),True,half,packed=args.packed_io)
    if args.gather_alignment:
        from alignment import rewrite_gather_alignment
        rewrite_gather_alignment(m)
    onnx.checker.check_model(m)
    out=args.dest;out.parent.mkdir(parents=True,exist_ok=True)
    onnx.save(m,out);print(f"{out}: {list(ARCHIVES)}, FP16 I/O {half}")
if __name__=="__main__":main()
