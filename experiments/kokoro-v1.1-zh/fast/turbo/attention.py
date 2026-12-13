"""Ablate shape arithmetic and FP32 projections in the exact 12-pass ALBERT body."""
import argparse
from pathlib import Path
import numpy as np
import onnx
from onnx import helper as h, numpy_helper as nh
from graphs import save
from decoder import prune


def tune(src,dest,mode):
    m=onnx.load(src,load_external_data=False)
    g=m.graph
    ws={x.name:x for x in g.initializer}
    def weight(k):
        return nh.to_array(ws[k],base_dir=str(src.parent))
    loop,=(n for n in g.node if n.name=="albert_12" and n.op_type=="Loop")
    assert weight(loop.input[0])==12
    cell=loop.attribute[0].g
    nodes=list(cell.node)
    assert len(nodes)==61
    # The Smart prefix never batches or pads tokens. The exported mask
    # expands ones, subtracts them from one, and selects zero on every cell.
    at=next(i for i,n in enumerate(g.node) if n.name=="albert_12")
    masks=list(g.node[at-14:at])
    assert [n.op_type for n in masks]==["ConstantOfShape","Shape","Gather","Unsqueeze","Gather",
        "Unsqueeze","Concat","Equal","Where","Unsqueeze","Expand","Sub","Cast","Where"]
    assert nh.to_array(masks[0].attribute[0].t).item()==1
    assert masks[9].input[0]==masks[0].output[0] and masks[10].input[0]==masks[9].output[0]
    assert masks[11].input[1]==masks[10].output[0] and weight(masks[11].input[0]).item()==1
    assert masks[12].input[0]==masks[13].input[2]==masks[11].output[0]
    assert masks[13].input[0]==masks[12].output[0] and nodes[30].input[1]==masks[13].output[0]
    assert nodes[30].op_type=="Add" and nodes[31].input[0]==nodes[30].output[0]
    nodes[31].input[0]=nodes[30].input[0]
    # Only the head layout is static. Preserve [batch, token count] at runtime.
    for j in (8,24,40,50):
        node=nodes[j]
        assert node.op_type=="Reshape" and nodes[j-1].op_type=="Concat"
        values=[int(weight(x).item()) for x in nodes[j-1].input[2:]]
        assert values==([768] if j==50 else [12,64])
        node.input[1]=f"albert/s{j}"
        g.initializer.append(nh.from_array(np.array([0,0,*values],np.int64),node.input[1]))
    assert [n.op_type for n in nodes[9:16]]==["Shape","Gather","Slice","Cast","Sqrt","Div","Sqrt"]
    assert weight(nodes[14].input[0]).item()==1
    for j in (26,28):
        assert nodes[j].op_type=="Mul" and nodes[j].input[1]==nodes[15].output[0]
        nodes[j].input[1]="albert/scale"
    g.initializer.append(nh.from_array(np.sqrt(np.array([1/8],np.float32)),"albert/scale"))
    if mode!="shape":
        rows=[0,16,32]
        for j in rows:
            assert nodes[j].op_type=="MatMul" and nodes[j].input[0]=="loop/hidden"
            assert nodes[j+1].op_type=="Add" and nodes[j+1].input[1]==nodes[j].output[0]
        qkv=np.concatenate([weight(nodes[j].input[1]) for j in rows],axis=1)
        bias=np.concatenate([weight(nodes[j+1].input[0]) for j in rows],axis=0)
        assert qkv.shape==(768,2304) and bias.shape==(2304,)
        g.initializer.extend([nh.from_array(qkv,"albert/w"),nh.from_array(bias,"albert/b")])
        if mode=="qkv":
            packed=[h.make_node("MatMul",["loop/hidden","albert/w"],["qkv/mm"]),
                    h.make_node("Add",["albert/b","qkv/mm"],["qkv/affine"]),
                    h.make_node("Split",["qkv/affine"],[nodes[j+1].output[0] for j in rows],
                                axis=-1,num_outputs=3)]
            nodes=packed+[n for j,n in enumerate(nodes) if j not in (0,1,16,17,32,33)]
        elif mode=="attention":
            n=h.make_node("Attention",["loop/hidden","albert/w","albert/b"],nodes[50].output,
                          domain="com.microsoft",num_heads=12)
            nodes=[n,*nodes[51:]]
        else:
            raise ValueError(mode)
    del cell.node[:]
    cell.node.extend(nodes)
    prune(cell)
    prune(g)
    save(m,dest)
    print(f"{mode}: {len(g.node)} -> loop x12, {len(cell.node)} nodes per pass")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("src",type=Path)
    p.add_argument("mode",choices=["shape","qkv","attention"])
    p.add_argument("out",type=Path)
    a=p.parse_args()
    tune(a.src,a.out,a.mode)
