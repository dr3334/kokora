"""Prepare a same-weights MatMul check and a new graph directory (encoder venv)."""
import argparse
from pathlib import Path
import shutil
import sys

import numpy as np
import onnx
from onnx import helper as h, numpy_helper as nh, TensorProto as T

HERE=Path(__file__).resolve().parent
BUILD=HERE.parent/"build"
sys.path.insert(0,str(HERE.parent))
from graphs import save,walk


def models(src,out,*,slim=False):
    out.mkdir(exist_ok=False,parents=True)
    m=onnx.load(src/"ready.onnx",load_external_data=False)
    w={x.name:x for x in m.graph.initializer}
    cell,=(n.attribute[0].g for n in m.graph.node if n.op_type=="Loop")
    shutil.copyfile(src/"packed.data",out/"packed.data")
    kinds={}
    count=0
    for node in cell.node:
        if node.op_type!="MatMul" or node.input[1] not in w:
            continue
        p=w[node.input[1]]
        assert sum(p.name in n.input for n in walk(m.graph))==1
        meta={a.key:a.value for a in p.external_data}
        assert set(meta)=={"location","length","offset"} and meta["location"]=="packed.data"
        k,n=p.dims
        size=int(meta["length"])
        assert size==4*k*n and k%256==n%16==0 and p.data_type==T.FLOAT
        with (out/"packed.data").open("r+b") as file:
            start=int(meta["offset"])
            file.seek(start)
            original=np.frombuffer(file.read(size),"<f4").reshape(k,n)
            panel=original.reshape(k,n//16,16).transpose(1,0,2).copy()
            file.seek(start)
            file.write(panel.tobytes())
        p.dims[:]=list(panel.shape)
        node.op_type="Linear16"
        node.domain="org.kokora.cpu"
        count+=1
        if (k,n) not in kinds:
            kinds[k,n]=True
            folder=out/f"{k}_{n}"
            folder.mkdir()
            for name,op,weight in [("mlas","MatMul",original),("panels","Linear16",panel)]:
                i=h.make_tensor_value_info("A",T.FLOAT,[1,"M",k])
                o=h.make_tensor_value_info("C",T.FLOAT,[1,"M",n])
                expr=h.make_node(op,["A","B"],["C"],domain=node.domain if op=="Linear16" else "")
                graph=h.make_graph([expr],name,[i],[o],[nh.from_array(weight,"B")])
                tiny=h.make_model(graph,opset_imports=list(m.opset_import),ir_version=m.ir_version)
                onnx.checker.check_model(tiny)
                save(tiny,folder/(name+".onnx"))
    assert count==6 and len(kinds)==3
    if slim:
        from attention import tune
        save(m,out/"full.onnx")
        tune(out/"full.onnx",out/"ready.onnx","shape")
    else:
        save(m,out/"ready.onnx")
    print(out,count,sorted(kinds))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--prefix",type=Path,default=BUILD/"raw")
    p.add_argument("--out",type=Path,default=BUILD/"linear")
    p.add_argument("--slim",action="store_true",help="Also remove the static ALBERT shape subgraph")
    a=p.parse_args()
    models(a.prefix,a.out,slim=a.slim)
