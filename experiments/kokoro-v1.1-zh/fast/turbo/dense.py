"""Exact-duration NP7 decoder. No padding is legal at this boundary."""
import argparse
from collections import Counter
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

import numpy as np

from decoder import BUILD, generate, compile_dla, FLAGS
from rewrite import B,D,Rewrite


def full(a,cap):
    g=a.graph
    assert [list(g.tensors[i].shape) for i in g.inputs]==[
        [1,514,cap],[1,22,120*cap+1],[1,128],[1,1,1,1],[1,1,1,1],
        [1,1,20*cap,1],[1,1,120*cap+1,1]]
    assert all(g.tensors[i].type==D.FLOAT16 for i in g.inputs)
    # At exactly d==cap, all physical mask entries and both ratios are
    # one. Cast, reshape and mean also send one to one. Propagate those
    # identities, rejecting any consumer that cannot be proved redundant.
    ones=set(g.inputs[3:])
    g.inputs=g.inputs[:3].copy()
    alias={}
    counts=Counter()
    for i,op in enumerate(a.ops):
        op.inputs=np.asarray([alias.get(x,x) for x in op.inputs],np.int32)
        from_ones=[v for v in op.inputs if v in ones]
        if not from_ones:
            continue
        out,=op.outputs
        kind=a.kind(i)
        if kind in (B.CAST,B.RESHAPE,B.MEAN) and from_ones==[op.inputs[0]]:
            if kind==B.MEAN:
                assert g.tensors[op.inputs[0]].shape[-1] in (10,20)
            ones.add(out)
            counts["identity"]+=1
        elif kind==B.MUL and len(from_ones)==1:
            x,=[t for t in op.inputs if t not in ones]
            assert np.array_equal(g.tensors[x].shape,g.tensors[out].shape)
            assert g.tensors[x].type==g.tensors[out].type
            assert not op.builtinOptions.fusedActivationFunction
            alias[out]=x
            counts["multiply"]+=1
        else:
            raise ValueError((i,kind,op.inputs))
        a.skip.add(i)
    assert all(k not in ones and k not in alias for k in g.outputs)
    assert counts["multiply"]>=246 and counts["identity"]==8
    print(cap,counts,flush=True)
    return a.pack()


def compile_exact(cap,out):
    # Work one plan at a time. Only the DLA and compilation log need to
    # survive. Hundreds of exported reference graphs need not coexist.
    plan=out/f"generator_{cap}.dla"
    if plan.exists():
        raise FileExistsError(plan)
    cached=BUILD/"spectra"/f"generator_{cap}.tflite"
    with TemporaryDirectory(prefix="exact-",dir=BUILD) as temp:
        tmp=Path(temp)
        raw=cached.read_bytes() if cached.exists() else generate(cap,True,True,scratch=tmp)
        graph=tmp/"exact.tflite"
        graph.write_bytes(full(Rewrite(raw),cap))
        del raw
        dest=tmp/"exact.dla"
        try:
            compile_dla(graph,dest,[*FLAGS,"--opt-bw"])
        finally:
            if dest.with_suffix(".log").exists():
                shutil.copyfile(dest.with_suffix(".log"),plan.with_suffix(".log"))
        dest.rename(plan)
        print(plan,plan.stat().st_size,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("caps",type=int,nargs="+")
    p.add_argument("--compile-to",type=Path,help="Compile and keep DLAs instead of exporting TFLite")
    args=p.parse_args()
    if not 31<=min(args.caps)<=max(args.caps)<=200 or len(set(args.caps))!=len(args.caps):
        p.error("Choose unique durations in 31..200 (source fixture is 31 frames)")
    out=args.compile_to or BUILD/"dense"
    BUILD.mkdir(exist_ok=True)
    out.mkdir(exist_ok=True,parents=True)
    for cap in args.caps:
        if args.compile_to:
            compile_exact(cap,out)
            continue
        name=f"generator_{cap}.tflite"
        src=BUILD/"spectra"/name
        raw=src.read_bytes() if src.exists() else generate(cap,True,True)
        data=full(Rewrite(raw),cap)
        with (out/name).open("xb") as f:
            f.write(data)
        del raw,data
