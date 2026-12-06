"""Compile the real decode.3 residual block in front of the unchanged 65 PCM TFLite."""
import argparse
from pathlib import Path
import sys
import numpy as np
import onnx
from onnx import numpy_helper as nh
import tflite as tf
import flatbuffers
from ai_edge_litert import schema_py_generated as S

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'encoder'))
from tflite_graph import Graph
sys.path.insert(0,str(ROOT/'waveopt'))
from build import unpack

D=65
C=1090
OUT=512
MID=D*20
META=140*D+3
LOW='/decoder/decoder/Concat_4_output_0'
ACOUSTIC='/decoder/decoder/decode.3/Div_4_output_0'
STYLE='/decoder/Slice_output_0'
STFT='/decoder/decoder/generator/Concat_3_output_0'
PREFIX='/decoder/decoder/decode.3/'
MODEL=ROOT/'models/kokoro-v1.0/onnx/model.onnx'
BASE=ROOT/'waveopt/release65/wave.tflite'

def pack(model):
    builder=flatbuffers.Builder(0)
    offset=model.Pack(builder)
    builder.Finish(offset,file_identifier=b'TFL3')
    return bytes(builder.Output())

def build_prefix(src):
    g=Graph()
    nodes={n.name:n for n in src.graph.node}
    ws={w.name:w for w in src.graph.initializer}

    def node(name,kind):
        n=nodes[PREFIX+name]
        assert n.op_type==kind
        return n,{a.name:onnx.helper.get_attribute_value(a) for a in n.attribute}

    def weight(name):
        return nh.to_array(ws[name])

    def r(x,shape):
        return g.op('RESHAPE',[x,g.int_const(shape)],shape,'Reshape')
    def sl(x,begin,shape):
        return g.op('SLICE',[x,g.int_const(begin),g.int_const(shape)],shape,'Slice')
    def tr(x,perm,shape):
        return g.op('TRANSPOSE',[x,g.int_const(perm)],shape,'Transpose')
    def bin(op,x,y,shape):
        return g.op(op,[x,y],shape,op.title())
    def scalar(x):
        return g.const(f'decode3/scalar/{x}',np.float32(x))

    features=g.tensor(LOW,[1,C,D])
    sty=g.tensor(STYLE,[1,128])
    info=g.tensor('bucket_info',[1,META])
    low=[1,1,D,C]
    high=[1,1,2*D,C]
    out=[1,1,2*D,OUT]
    x=r(tr(features,[0,2,1],[1,D,C]),low)
    scale=r(sl(info,[0,0],[1,1]),[1,1,1,1])
    mid=sl(info,[0,2],[1,MID])
    def mask_at(frames):
        # Mid-band has 20d valid frames, so sampling every 20 or 10 positions
        # gives exactly d or 2d valid frames without changing the metadata ABI.
        part=sl(r(mid,[1,1,frames,MID//frames]),[0,0,0,0],[1,1,frames,1])
        return part
    mask_d,mask_2d=mask_at(D),mask_at(2*D)
    x=bin('MUL',x,mask_d,low)

    def adain(name,x,shape,mask):
        n,attrs=node(name+'/fc/Gemm','Gemm')
        assert n.input[0]==STYLE and attrs=={'alpha':1.,'beta':1.,'transB':1}
        c=shape[3]
        w,b=[weight(t) for t in n.input[1:]]
        assert w.shape==(2*c,128) and b.shape==(2*c,)
        gain_bias=g.op('FULLY_CONNECTED',[sty,g.const(n.input[1],w),g.const(n.input[2],b)],[1,2*c],'FullyConnected')
        gain_bias=r(gain_bias,[1,1,1,2*c])
        stat=[1,1,1,c]
        gain=bin('ADD',sl(gain_bias,[0,0,0,0],stat),scalar(1.),stat)
        bias=sl(gain_bias,[0,0,0,c],stat)
        def valid_mean(t):
            t=bin('MUL',t,mask,shape)
            t=g.op('MEAN',[t,g.int_const([2])],stat,'Reducer',KeepDims=True)
            return bin('MUL',t,scale,stat)
        centered=bin('SUB',x,valid_mean(x),shape)
        var=valid_mean(bin('MUL',centered,centered,shape))
        eps=float(weight(nodes[PREFIX+name+'/Add_2'].input[1]))
        std=g.op('SQRT',[bin('ADD',var,scalar(eps),stat)],stat)
        normalized=bin('DIV',centered,std,shape)
        return bin('ADD',bin('MUL',gain,normalized,shape),bias,shape)

    def leaky(name,x,shape):
        _,attrs=node(name,'LeakyRelu')
        return g.op('LEAKY_RELU',[x],shape,'LeakyRelu',Alpha=attrs['alpha'])

    def conv(name,x,shape):
        n,attrs=node(name,'Conv')
        w=weight(n.input[1])
        assert attrs=={'dilations':[1],'group':1,'kernel_shape':[w.shape[2]],
                       'pads':[w.shape[2]//2]*2,'strides':[1]}
        assert w.shape[0]==shape[3]
        bias=weight(n.input[2]) if len(n.input)==3 else np.zeros(w.shape[0],np.float32)
        w=w.transpose(0,2,1)[:,None,:,:].copy()
        return g.op('CONV_2D',[x,g.const(n.input[1]+'.ohwi',w),g.const(n.name+'.bias',bias)],shape,'Conv2D',
                    Padding=tf.Padding.SAME,StrideH=1,StrideW=1,DilationHFactor=1,DilationWFactor=1)

    def interleave(a,b,length,channels):
        pair=g.op('CONCATENATION',[a,b],[1,1,length,2*channels],'Concatenation',Axis=3)
        return r(pair,[1,1,2*length,channels])

    # The bias-free 1x1 shortcut commutes with nearest-neighbor repeat.
    resize,atr=node('upsample/Resize','Resize')
    assert resize.input[0]==LOW and weight(resize.input[2]).tolist()==[1,1,2]
    assert [atr[k] for k in ('mode','coordinate_transformation_mode','nearest_mode')]==[b'nearest',b'asymmetric',b'floor']
    shortcut=conv('conv1x1/Conv',x,[1,1,D,OUT])
    shortcut=interleave(shortcut,shortcut,D,OUT)

    y=leaky('actv/LeakyRelu',adain('norm1',x,low,mask_d),low)
    y=bin('MUL',y,mask_d,low)
    n,attrs=node('pool/ConvTranspose','ConvTranspose')
    assert attrs=={'dilations':[1],'group':C,'kernel_shape':[3],'output_padding':[1],'pads':[1,1],'strides':[2]}
    w,b=weight(n.input[1]),weight(n.input[2])
    assert w.shape==(C,1,3) and b.shape==(C,)
    def wconst(j):
        return g.const(n.input[1]+f'.tap{j}',w[:,0,j].reshape(1,1,1,C))
    bias=g.const(n.input[2],b.reshape(1,1,1,C))
    padded=g.op('PAD',[y,g.int_const([[0,0],[0,0],[0,1],[0,0]])],[1,1,D+1,C],'Pad')
    nxt=sl(padded,[0,0,1,0],low)
    even=bin('ADD',bin('MUL',y,wconst(1),low),bias,low)
    odd=bin('ADD',bin('ADD',bin('MUL',y,wconst(2),low),bin('MUL',nxt,wconst(0),low),low),bias,low)
    y=interleave(even,odd,D,C)
    y=conv('conv1/Conv',bin('MUL',y,mask_2d,high),out)
    y=leaky('actv_1/LeakyRelu',adain('norm2',y,out,mask_2d),out)
    y=conv('conv2/Conv',bin('MUL',y,mask_2d,out),out)
    divisor=float(weight(nodes[PREFIX+'Div_4'].input[1]))
    y=bin('DIV',bin('ADD',y,shortcut,out),scalar(divisor),out)
    y=bin('MUL',y,mask_2d,out)
    return g.finish([features,sty,info],y)

def fuse(pfx,base):
    front,model=unpack(pfx),unpack(base)
    a,b=model.subgraphs[0],front.subgraphs[0]
    features,stft,sty,info=map(int,a.inputs)
    assert a.tensors[features].name.decode()==ACOUSTIC
    assert list(a.tensors[features].shape)==[1,512,130]
    # Replace the old NCT->NHWC acoustic-input adapter rather than adding a
    # separate boundary tensor copy in front of it.
    first,second=a.operators[:2]
    assert model.operatorCodes[first.opcodeIndex].builtinCode==tf.BuiltinOperator.TRANSPOSE
    assert model.operatorCodes[second.opcodeIndex].builtinCode==tf.BuiltinOperator.RESHAPE
    assert int(first.inputs[0])==features and int(second.inputs[0])==int(first.outputs[0])
    old=int(second.outputs[0])
    assert list(a.tensors[old].shape)==[1,1,130,512]
    assert list(a.tensors[int(stft)].shape)==[1,22,7801]
    assert list(a.tensors[int(info)].shape)==[1,9103]

    off=len(a.tensors); boff=len(model.buffers); coff=len(model.operatorCodes)
    for t in b.tensors:
        if t.buffer: t.buffer+=boff
        a.tensors.append(t)
    model.buffers+=front.buffers
    model.operatorCodes+=front.operatorCodes
    remap=dict(zip(list(map(int,b.inputs))[1:],[sty,info],strict=True))
    def shift(i):
        return remap.get(int(i),int(i)+off) if i>=0 else -1
    for op in b.operators:
        op.inputs=np.array([shift(i) for i in op.inputs],np.int32)
        op.outputs=np.array([shift(i) for i in op.outputs],np.int32)
        op.opcodeIndex+=coff
    replacement=shift(b.outputs[0])
    for op in a.operators[2:]:
        assert features not in op.inputs and int(first.outputs[0]) not in op.inputs
        op.inputs=np.array([replacement if i==old else i for i in op.inputs],np.int32)
    a.operators=b.operators+a.operators[2:]
    a.inputs=np.array([shift(b.inputs[0]),stft,sty,info],np.int32)
    return pack(model)

if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--dest',type=Path,default=Path(__file__).parent)
    args=cli.parse_args()
    args.dest.mkdir(parents=True,exist_ok=True)
    prefix=build_prefix(onnx.load(MODEL))
    (args.dest/'decode3_prefix.tflite').write_bytes(prefix)
    fused=fuse(prefix,BASE.read_bytes())
    (args.dest/'decode3_pcm65.tflite').write_bytes(fused)
    print(f'Prefix TFLite: {len(prefix):,} B; fused: {len(fused):,} B')
