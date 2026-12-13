"""Check the actual ONNX If tree or native plan selector, without timing on PC."""
import argparse
import os
from collections import Counter
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import onnx
import onnxruntime as ort
from onnx import helper as h, numpy_helper as nh, TensorProto as T

from measure import DOZEN, NARRATION, FAST


def inspect_partition():
    abi = json.loads((FAST.parent/"release-abi.json").read_text())
    graph = onnx.load(FAST.parent/"export/model.onnx",load_external_data=False).graph
    by_value = {v:n for n in graph.node for v in n.output}
    low = "/decoder/decoder/Concat_output_0"
    # The three pieces of low are reused in residual branches in the source.
    # The DLA recreates the branches by slicing low, not by running their CPU ancestors.
    assert by_value[low].op_type=="Concat" and list(by_value[low].input)==[
        "/encoder/MatMul_1_output_0","/decoder/decoder/F0_conv/Conv_output_0",
        "/decoder/decoder/N_conv/Conv_output_0"]
    def trace(bound):
        ops={}
        def visit(v):
            if v in bound or v not in by_value:
                return
            node = by_value[v]
            if node.name in ops:
                return
            assert node.name.startswith("/decoder/decoder/")
            ops[node.name]=node.op_type
            for x in node.input:
                visit(x)
        visit(abi["spectrum"])
        return ops
    old=trace(set(abi["inputs"]))
    new=trace({low,*by_value[low].input,*abi["inputs"][1:]})
    assert old.items()<=new.items() and (len(graph.node),len(old),len(new))==(2463,973,1155)
    return dict(export_nodes=len(graph.node),previous=len(old),decoder=len(new),
                source_operators=Counter(new.values()))


def check(folder,native=None):
    model = onnx.load(folder/"tail.onnx")
    onnx.checker.check_model(model)
    meta={p.key:p.value for p in model.metadata_props}
    caps=tuple(map(int,meta["zh11.capacities"].split()))
    assert caps in (DOZEN,NARRATION)
    assert (folder/"weights.bin").stat().st_size==int(meta["zh11.shared_bytes"])>0
    g = model.graph
    ports=[p.name for p in g.input]
    assert ports==["acoustic","excitation","vocoder_style"]
    assert [x.op_type for x in g.node[-2:]]==["Overlap20Fp16","Mul"]
    assert g.node[-3].output[0]==g.node[-2].input[0]
    assert g.node[-2].output[0]==g.node[-1].input[0]
    gain,=(x for x in g.initializer if x.name==g.node[-1].input[1])
    assert nh.to_array(gain).item()==np.float32(2/3)
    if g.node[-3].op_type=="NeuronDecoderBankFp16":
        assert [x.op_type for x in g.node[:2]]==["Shape","Gather"] and len(g.node)==5
        assert g.node[0].input[0]==ports[1] and g.node[1].output[0]==g.node[-2].input[1]
        assert list(g.node[-3].input)==ports and g.node[-3].domain=="org.kokora.neuron"
        full=list(map(int,meta.get("zh11.exact","").split()))
        assert full==sorted(set(full)) and all(1<=d<=200 for d in full)
        files=[f"generator_{d}.dla" for d in caps]+[f"full_{d}.dla" for d in full]
        assert all((folder/name).stat().st_size>0 for name in files)
        names=[f"full_{d}.dla" if d in full else f"generator_{next(c for c in caps if c>=d)}.dla"
               for d in range(1,caps[-1]+1)]
        if native:
            args=[str(native),meta["zh11.capacities"]]
            if full:
                args.append(meta["zh11.exact"])
            if native.suffix!=".exe" and sys.platform=="win32":
                args=["wsl","-d",os.environ.get("KOKORA_WSL","Ubuntu-22.04"),"--exec",native.as_posix(),*args[1:]]
            actual=subprocess.check_output(args,text=True).splitlines()
            assert actual==names
        return dict(selector_hits=Counter(names),caps=caps,exact=full,shared_bytes=int(meta["zh11.shared_bytes"]),
                    checked_native=bool(native))
    assert caps==DOZEN and g.node[-3].op_type=="If" and "zh11.exact" not in meta and not native
    seen=[]
    def replace(branch):
        for node in branch.node:
            if node.op_type=="If":
                for attr in node.attribute:
                    replace(attr.g)
                    out,=attr.g.output
                    out.CopyFrom(h.make_tensor_value_info(out.name,T.INT64,[]))
            elif node.op_type=="NeuronDecoderFp16":
                attrs={a.name:h.get_attribute_value(a) for a in node.attribute}
                cap=attrs["capacity"]
                archive=f"generator_{cap}.dla"
                assert list(node.input)==ports and node.domain=="org.kokora.neuron"
                assert attrs["archive"]==archive.encode() and attrs["out_shape"]==[1,22,120*cap+1]
                assert (folder/archive).stat().st_size>0
                seen.append(cap)
                node.CopyFrom(h.make_node("Constant",[],list(node.output),value=nh.from_array(np.array(cap,np.int64))))
    replace(g)
    assert tuple(sorted(seen))==DOZEN
    del g.node[-2:]
    g.output[0].CopyFrom(h.make_tensor_value_info(g.node[-1].output[0],T.INT64,[]))
    g.initializer.remove(gain)
    onnx.checker.check_model(model)
    opts=ort.SessionOptions()
    opts.intra_op_num_threads=1
    opts.graph_optimization_level=ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    session=ort.InferenceSession(model.SerializeToString(),opts,providers=["CPUExecutionProvider"])
    received=Counter()
    for d in range(1,201):
        values=[np.zeros(s,np.float32) for s in ((1,514,d),(1,22,120*d+1),(1,128))]
        result,=session.run(None,dict(zip(ports,values)))
        assert int(result)==next(c for c in DOZEN if c>=d),(d,result)
        received[str(int(result))]+=1
    return dict(selector_hits=received,shared_bytes=int(meta["zh11.shared_bytes"]))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder",type=Path)
    p.add_argument("--native",type=Path,help="check_plans binary; under WSL, use a repository-relative path")
    a=p.parse_args()
    print(json.dumps({**inspect_partition(),**check(a.folder,a.native)},indent=2))
