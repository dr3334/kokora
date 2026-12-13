"""Extend the NP7 cut through all five acoustic residual blocks; keep excitation on CPU."""
from pathlib import Path
import argparse
import sys

import numpy as np
import onnx
from onnx import helper as h, numpy_helper as nh
import tflite as tf

from rewrite import HERE, Rewrite, B, D, FLAGS, compile_dla, source_for, FAST
from graphs import save,walk

ROOT=FAST.parents[2]
sys.path.insert(0,str(ROOT/"encoder"))
from tflite_graph import Graph

BUILD=HERE/"build"
P="/decoder/decoder/"
LOW=P+"Concat_output_0"
OLD=P+"decode.3/Div_4_output_0"


def prefix(cap):
    """Use the original normalized v1.1 weights; never substitute the v1.0 graph."""
    src=onnx.load(FAST.parent/"export/model.onnx")
    nodes={n.name[len(P):]:n for n in src.graph.node if n.name.startswith(P)}
    weights={w.name:w for w in src.graph.initializer}
    def read(n,op):
        node=nodes[n]
        assert node.op_type==op,(n,node.op_type)
        return node,{a.name:h.get_attribute_value(a) for a in node.attribute}
    def wt(name):
        return nh.to_array(weights[name])
    g=Graph()
    x=g.tensor("low",[1,514,cap])
    style=g.tensor("style",[1,128])
    ratio=g.tensor("ratio",[1,1,1,1])
    mid=g.tensor("mask",[1,1,cap*20,1])
    def r(a,s):
        return g.op("RESHAPE",[a,g.int_const(s)],s,"Reshape")
    def sl(a,offset,s):
        return g.op("SLICE",[a,g.int_const([0,0,0,offset]),g.int_const(s)],s,"Slice")
    def binary(op,a,b,s):
        return g.op(op,[a,b],s,op.title())
    def c(f):
        return g.const("const/"+str(f),np.float32(f))
    def mean(z,axis,shape):
        return g.op("MEAN",[z,g.int_const([axis])],shape,"Reducer",KeepDims=True)
    def concat(a,b,shape):
        return g.op("CONCATENATION",[a,b],shape,"Concatenation",Axis=3)
    def residual(n,a,shape):
        node,params=read(n+"/Conv","Conv")
        w=wt(node.input[1])
        k=w.shape[2]
        assert params==dict(dilations=[1],group=1,kernel_shape=[k],pads=[k//2,k//2],strides=[1])
        assert w.shape[0]==shape[-1]
        b=wt(node.input[2]) if len(node.input)==3 else np.zeros(w.shape[0],np.float32)
        return g.op("CONV_2D",[a,g.const(n+"/W",w.transpose(0,2,1)[:,None,:,:]),g.const(n+"/b",b)],
                    shape,"Conv2D",Padding=tf.Padding.SAME,StrideH=1,StrideW=1,DilationHFactor=1,DilationWFactor=1)
    masks={d:mean(r(mid,[1,1,d,cap*20//d]),3,[1,1,d,1]) for d in (cap,2*cap)}
    def masked(z,shape):
        return binary("MUL",z,masks[shape[2]],shape)

    def activate(n,index,a,shape):
        path=f"{n}/norm{index}"
        channels=shape[3]
        stat=[1,1,1,channels]
        fc,opts=read(path+"/fc/Gemm","Gemm")
        assert fc.input[0]=="/decoder/Slice_output_0" and opts==dict(alpha=1.,beta=1.,transB=1)
        w,b=[wt(t) for t in fc.input[1:]]
        assert w.shape==(2*channels,128) and b.shape==(2*channels,)
        linear=g.op("FULLY_CONNECTED",[style,g.const(fc.input[1],w),g.const(fc.input[2],b)],
                    [1,2*channels],"FullyConnected")
        params=r(linear,[1,1,1,2*channels])
        gamma=binary("ADD",sl(params,0,stat),c(1.),stat)
        offset=sl(params,channels,stat)
        def moment(y):
            return binary("MUL",mean(masked(y,shape),2,stat),ratio,stat)
        center=binary("SUB",a,moment(a),shape)
        var=moment(binary("MUL",center,center,shape))
        eps=float(wt(nodes[path+"/Add_2"].input[1]).item())
        denom=g.op("SQRT",[binary("ADD",var,c(eps),stat)],stat)
        z=binary("ADD",binary("MUL",center,binary("DIV",gamma,denom,stat),shape),offset,shape)
        _,args=read(n+("/actv/" if index==1 else "/actv_1/")+"LeakyRelu","LeakyRelu")
        return masked(g.op("LEAKY_RELU",[z],shape,"LeakyRelu",Alpha=args["alpha"]),shape)

    def double(z,channels):
        return r(concat(z,z,[1,1,cap,2*channels]),[1,1,2*cap,channels])
    def upsample(z):
        # K=3 channel-wise transpose convolution, stride 2, padding 1.
        node,args=read("decode.3/pool/ConvTranspose","ConvTranspose")
        assert args==dict(dilations=[1],group=1090,kernel_shape=[3],output_padding=[1],pads=[1,1],strides=[2])
        w,b=[wt(t) for t in node.input[1:]]
        low=[1,1,cap,1090]
        def tap(k):
            return g.const("tap"+str(k),w[:,0,k].reshape(1,1,1,1090))
        bias=g.const("poolbias",b.reshape(1,1,1,1090))
        padded=g.op("PAD",[z,g.int_const([[0,0],[0,0],[0,1],[0,0]])],[1,1,cap+1,1090],"Pad")
        nxt=g.op("SLICE",[padded,g.int_const([0,0,1,0]),g.int_const(low)],low,"Slice")
        even=binary("ADD",binary("MUL",z,tap(1),low),bias,low)
        odd=binary("ADD",binary("ADD",binary("MUL",z,tap(2),low),binary("MUL",nxt,tap(0),low),low),bias,low)
        high=[1,1,cap*2,1090]
        return masked(r(concat(even,odd,[1,1,cap,2180]),high),high)

    # The first 512 channels feed the ASR residual. Pitch and noise are reused
    # in their original order in each of the next four concatenations.
    low=[1,1,cap,514]
    z=r(g.op("TRANSPOSE",[x,g.int_const([0,2,1])],[1,cap,514],"Transpose"),low)
    asr=residual("asr_res/asr_res.0",sl(z,0,[1,1,cap,512]),[1,1,cap,64])
    aux=concat(asr,sl(z,512,[1,1,cap,2]),[1,1,cap,66])
    for n in ("encode","decode.0","decode.1","decode.2","decode.3"):
        last=n=="decode.3"
        if n!="encode":
            low=[1,1,cap,1090]
            z=concat(z,aux,low)
        width=512 if last else 1024
        out=[1,1,2*cap if last else cap,width]
        shortcut=residual(n+"/conv1x1",z,[1,1,cap,width])
        y=activate(n,1,z,low)
        if last:
            resize,attrs=read(n+"/upsample/Resize","Resize")
            assert wt(resize.input[2]).tolist()==[1,1,2]
            assert [attrs[k] for k in ("mode","coordinate_transformation_mode","nearest_mode")]==[b"nearest",b"asymmetric",b"floor"]
            shortcut=double(shortcut,width)
            y=upsample(y)
        y=residual(n+"/conv1",y,out)
        y=residual(n+"/conv2",activate(n,2,y,out),out)
        gain=float(wt(nodes[n+("/Div_4" if last else "/Div_3")].input[1]).item())
        z=binary("DIV",binary("ADD",y,shortcut,out),c(gain),out)
    return g.finish([x,style,ratio,mid],masked(z,out))


def fuse(a,cap):
    front=Rewrite(prefix(cap))
    g=a.graph
    def logical(idx):
        t=g.inputs[idx]
        if g.tensors[t].type==D.FLOAT16:
            i,=a.users[t]
            assert a.kind(i)==B.CAST
            t=a.ops[i].outputs[0]
        return t
    x=logical(0)
    first,=a.users[x]
    second,=a.users[a.ops[first].outputs[0]]
    assert a.kind(first)==B.TRANSPOSE and a.kind(second)==B.RESHAPE
    old=a.ops[second].outputs[0]
    assert list(g.tensors[old].shape)==[1,1,2*cap,512]
    for i in {x,g.inputs[0]}:
        g.tensors[i].shape=np.array([1,514,cap],np.int32)
    f=front.graph
    mapping=dict(zip(f.inputs,[x,logical(2),logical(3),logical(5)],strict=True))
    mapping[f.outputs[0]]=old
    offset=len(a.model.buffers)
    for i,t in enumerate(f.tensors):
        if i not in mapping:
            mapping[i]=len(g.tensors)
            if t.buffer: t.buffer+=offset
            t.name=b"decoder/"+t.name
            g.tensors.append(t)
    a.model.buffers.extend(front.model.buffers)
    codes={}
    for i,code in enumerate(front.model.operatorCodes):
        codes[i]=len(a.model.operatorCodes)
        a.model.operatorCodes.append(code)
    for op in f.operators:
        op.opcodeIndex=codes[op.opcodeIndex]
        op.inputs=np.array([mapping[t] for t in op.inputs],np.int32)
        op.outputs=np.array([mapping[t] for t in op.outputs],np.int32)
    consumer=min(a.users[old])
    a.insert[consumer].extend(f.operators)
    a.skip.update((first,second))
    return a.pack()


def generate(cap,square,spectrum=False,phase=False,*,scratch=None):
    if not square:
        a=Rewrite((BUILD/f"ports/generator_{cap}.tflite").read_bytes())
    else:
        if spectrum and cap in (32,65,128):
            directory="bucket-fold-fp16io" if cap==65 else f"bucket{cap}-fold-fp16io"
            source=BUILD/"half-src"/directory/"late.tflite"
            if not source.exists():
                from archives import export
                export(cap,BUILD/"half-src")
        else:
            source=source_for(cap,FAST/"build/smp" if cap==160 else scratch or BUILD/"narrow")
        a=Rewrite(source.read_bytes())
        a.snake(3,completed=True,phase_units=phase)
        a.adain()
        a.separate(cap)
        a=Rewrite(a.pack())
    return fuse(a,cap)


def prune(graph):
    used={t.name for t in graph.output}
    for i in reversed(range(len(graph.node))):
        n=graph.node[i]
        if used.intersection(n.output):
            used.update(n.input)
            for a in n.attribute:
                if a.type==a.GRAPH:
                    used.update(x for op in walk(a.g) for x in op.input)
        else:
            del graph.node[i]
    for a in (graph.initializer,graph.value_info):
        for i in reversed(range(len(a))):
            if a[i].name not in used:
                del a[i]


def graphs(src,tail,dest):
    m=onnx.load(src,load_external_data=False)
    g=m.graph
    gate,=(n for n in g.node if n.name=="render_or_split")
    render,=(a.g for a in gate.attribute if a.name=="then_branch")
    empty,=(a.g for a in gate.attribute if a.name=="else_branch")
    assert render.output[0].name==OLD and g.output[0].name=="acoustic"
    assert any(LOW in n.output for n in render.node)
    render.output[0].name=LOW
    for output in (render.output[0],empty.output[0],g.output[0]):
        output.type.tensor_type.shape.dim[1].dim_value=514
    buf,=(v for v in empty.initializer if v.name==empty.output[0].name)
    buf.dims[1]=514
    prune(render)
    prune(g)
    save(m,dest/"ready.onnx")
    m=onnx.load(tail)
    m.graph.input[0].type.tensor_type.shape.dim[1].dim_value=514
    # Keep the existing selector in units of 2d. Its input now has d columns.
    def change(g):
        for i in reversed(range(len(g.node))):
            n=g.node[i]
            if n.op_type.startswith("NeuronRunMasks"):
                n.op_type=n.op_type.replace("NeuronRunMasks","NeuronDecoder")
            for attr in n.attribute:
                if attr.type==attr.GRAPH: change(attr.g)
            if n.name.endswith("/a") and n.op_type=="Gather":
                old=n.output[0]
                n.output[0]=old+"/actual_d"
                g.node.insert(i+1,h.make_node("Mul",[n.output[0],"low/to_double"],[old],name=old+"/to_double"))
    change(m.graph)
    m.graph.initializer.append(nh.from_array(np.array(2,np.int64),"low/to_double"))
    onnx.checker.check_model(m)
    save(m,dest/"tail.onnx")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("caps",type=int,nargs="+")
    p.add_argument("--square",action="store_true")
    p.add_argument("--spectrum",action="store_true",help="Uniform FP16 spectrum ABI, completed cubic")
    p.add_argument("--source-only",action="store_true",help="Write TFLite for compile.py, without a default DLA")
    p.add_argument("--phase",action="store_true",help="Move the Snake channel scale to adjacent ops")
    a=p.parse_args()
    if a.phase: a.spectrum=True
    if not all(1<=c<=200 or (a.spectrum and c in (216,240)) for c in a.caps) or len(set(a.caps))!=len(a.caps):
        p.error("Use unique capacities in 1..200; spectral narration also accepts 216, 240")
    dest=BUILD/("phase" if a.phase else "spectra" if a.spectrum else "square" if a.square else "decoder")
    dest.mkdir(exist_ok=True)
    if not a.spectrum and not (dest/"ready.onnx").exists():
        graphs(BUILD/"ready.onnx",BUILD/"mix/tail.onnx",dest)
    for cap in a.caps:
        dst=dest/f"generator_{cap}.dla"
        if dst.exists() and not a.source_only: raise FileExistsError(dst)
        lite=dst.with_suffix(".tflite")
        if not lite.exists():
            lite.write_bytes(generate(cap,a.square or a.spectrum,a.spectrum,a.phase))
        if not a.source_only:
            compile_dla(lite,dst,[f for f in FLAGS if not f.startswith("--l1-")])
