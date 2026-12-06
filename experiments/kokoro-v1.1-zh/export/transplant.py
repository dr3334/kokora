"""Put official v1.1-zh weights in Kokoro's release STFT and NPU cut topology."""
import collections
import argparse
import json
from pathlib import Path
import re
import numpy as np
import onnx
from onnx import numpy_helper
from checkpoint_fp32 import load_checkpoint

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
ORIG=ROOT/"models/kokoro-v1.0/onnx/model.onnx"
CHECKPOINT=HERE.parent/"source/kokoro-v1_1-zh.pth"

def key(name):
    if name.startswith("encoder."):
        return name[len("encoder."):]
    if name.startswith("decoder.decoder."):
        return "decoder."+name[len("decoder.decoder."):]
    return name

def node_path(node):
    name=node.name.removeprefix("/").rsplit("/",1)[0].replace("/",".")
    name=key(name)
    if name.startswith(("F0.","N.","F0_proj","N_proj","shared.")) or name=="shared":
        name="predictor."+name
    name=re.sub(r"(text_encoder\.cnn\.(\d+))\.cnn\.\2\.",r"\1.",name)
    return name.replace("decoder.asr_res.asr_res.", "decoder.asr_res.")

def weight_map(m,state):
    got=collections.defaultdict(list)
    used=set()
    by_name={v.name:v for v in m.graph.initializer}
    producer={o:n for n in m.graph.node for o in n.output}
    def take(k):
        used.add(k)
        return state[k]
    def setmap(name,source,value):
        arr=by_name[name]
        if tuple(arr.dims)!=value.shape:
            raise ValueError(f"Disagreeing shape {name}: {(tuple(arr.dims),value.shape)} from {source}")
        if arr.data_type!=onnx.TensorProto.FLOAT:
            raise ValueError(f"Unexpected non-float parameter {name}")
        if got[name] and not np.array_equal(got[name][0][1],value):
            raise ValueError(f"Competing replacements for {name}: {got[name][0][0]} vs {source}")
        got[name].append((source,value))
    def lstm(p,role):
        # PyTorch [input,forget,cell,output] to ONNX [input,output,forget,cell].
        def iofg(x):
            return np.concatenate(np.split(x,4,axis=0)[0:1]+[np.split(x,4,axis=0)[3]]+
                                  np.split(x,4,axis=0)[1:3],axis=0)
        s=[]
        for d in ("","_reverse"):
            if role=="bias":s.append(np.concatenate([iofg(take(p+f".bias_{gate}_l0"+d)) for gate in ("ih","hh")]))
            else:s.append(iofg(take(p+f".weight_{role}_l0"+d)))
        return np.stack(s)
    def normalize(p):
        v=take(p+".weight_v"); g=take(p+".weight_g")
        axes=tuple(range(1,v.ndim))
        # Weight-norm parametrization uses all dimensions other than dimension 0.
        return v*(g/np.sqrt(np.sum(v*v,axis=axes,keepdims=True,dtype=np.float32)))
    for i in m.graph.initializer:
        k=key(i.name)
        if k in state:
            setmap(i.name,k,take(k))
    for n in m.graph.node:
        def patch(index,source,value):
            setmap(n.input[index],source,value)
        if n.op_type in ("Conv","ConvTranspose"):
            p=node_path(n)
            if p+".weight_v" in state:
                patch(1,p+".weight_g+weight_v",normalize(p))
            elif p+".weight" in state:
                patch(1,p+".weight",take(p+".weight"))
        elif n.op_type=="MatMul" and n.input[1] in by_name:
            p=node_path(n)
            p=re.sub(r"((?:attention\.(?:query|key|value|dense)|ffn(?:_output)?))_\d+$",r"\1",p)
            if p+".weight" in state:
                patch(1,p+".weight transposed",take(p+".weight").T)
        elif n.op_type=="LSTM":
            p=node_path(n)
            for j,role in enumerate(("ih","hh","bias"),1):
                patch(j,p+" "+role+" packed-iofc",lstm(p,role))
        elif n.op_type=="Mul" and n.input[0] in by_name and "/Reciprocal" in n.input[0]:
            # The release topology folds 1/alpha into an additional constant.
            # Recover its precise partner from the same Snake's x*alpha input.
            sq=producer[n.input[1]]
            sine=producer[sq.input[0]]
            scale=producer[sine.input[0]]
            if (sq.op_type,sine.op_type,scale.op_type)!=("Pow","Sin","Mul"):
                raise ValueError(f"Unexpected Snake topology for {n.name}")
            name=scale.input[0]
            p=key(name)
            if not np.array_equal(np.reciprocal(numpy_helper.to_array(by_name[name])),
                                  numpy_helper.to_array(by_name[n.input[0]])):
                raise ValueError(f"Original inverse does not match alpha: {n.name}")
            patch(0,p+" reciprocal",np.reciprocal(take(p)))
    return got,used

def main(out=HERE):
    m=onnx.load(ORIG)
    state=load_checkpoint(CHECKPOINT)
    got,used=weight_map(m,state)
    remaining={}
    consumers=collections.defaultdict(list)
    for n in m.graph.node:
        for j,x in enumerate(n.input):
            consumers[x].append([n.name,n.op_type,j])
    for i in m.graph.initializer:
        if i.name not in got and i.data_type==onnx.TensorProto.FLOAT:
            remaining[i.name]={"shape":list(i.dims),"consumers":consumers[i.name]}
    missing=sorted(set(state)-used)
    audit={
        "checkpoint_tensors":len(state),
        "mapped_checkpoint_tensors":len(used),
        "onnx_initializers_replaced":len(got),
        "missing_checkpoint_keys":missing,
        "onnx_unmapped_fp32_initializers":remaining,
        "checkpoint_sources_for_replacement":{k:sorted({x[0] for x in rows}) for k,rows in got.items()},
    }
    out.mkdir(parents=True, exist_ok=True)
    (out/"weight-map.json").write_text(json.dumps(audit,indent=2)+"\n",encoding="utf-8")
    print("mapped",len(used),"/",len(state),"unmapped",missing,"remaining float",len(remaining),flush=True)
    for name in [n for n,v in remaining.items() if np.prod(v["shape"])>2]:
        print("unmapped float array",name,remaining[name],flush=True)
    # The official forward takes ALBERT's last hidden state, never its pooled
    # output. These two keys are intentionally absent from the release graph.
    if missing!=["bert.pooler.bias","bert.pooler.weight"]:
        raise ValueError("Checkpoint has unexpected unmapped trained keys")
    for i in m.graph.initializer:
        if i.name in got:
            i.CopyFrom(numpy_helper.from_array(np.ascontiguousarray(got[i.name][0][1]),i.name))
    onnx.checker.check_model(m)
    target=out/"model.onnx"
    tmp=target.with_suffix(".onnx.part")
    onnx.save(m,tmp)
    tmp.replace(target)

if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=HERE)
    main(parser.parse_args().out_dir)
