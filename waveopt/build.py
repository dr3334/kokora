"""Fuse the iSTFT tail into a compiled-generator input graph without materializing NCT bins."""
from pathlib import Path
from copy import deepcopy
import argparse,sys
import numpy as np,onnx,flatbuffers,tflite as tf
from onnx import numpy_helper as nh
from ai_edge_litert import schema_py_generated as S
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'encoder'))
from tflite_graph import Graph

def unpack(b): return S.ModelT.InitFromObj(S.Model.GetRootAsModel(b))
def attach(model,tail,ports,pos):
    a,b=model.subgraphs[0],tail.subgraphs[0]
    # Keep the model inputs and all existing operator codes. Feed NHWC logits
    # and the already constructed high-rate validity mask directly to the tail.
    a.operators=a.operators[:pos+1]
    offsets=len(a.tensors);nb=len(model.buffers); nc=len(model.operatorCodes)
    remap={int(k):int(v) for k,v in zip(b.inputs,ports)}
    for t in b.tensors:
        if t.buffer:t.buffer+=nb
        a.tensors.append(t)
    model.buffers+=tail.buffers;model.operatorCodes+=tail.operatorCodes
    for op in b.operators:
        op.inputs=np.array([remap.get(int(i),int(i)+offsets) if i>=0 else -1 for i in op.inputs],np.int32)
        op.outputs=np.asarray(op.outputs,dtype=np.int32)+offsets;op.opcodeIndex+=nc;a.operators.append(op)
    a.outputs=b.outputs+offsets
    buf=flatbuffers.Builder(0);root=model.Pack(buf);buf.Finish(root,file_identifier=b'TFL3')
    return buf.Output()

def build(cap,existing,dest):
    base=unpack(existing.read_bytes());a=base.subgraphs[0];W=120*cap+1
    conv=next((j for j in reversed(range(len(a.operators))) if base.operatorCodes[a.operators[j].opcodeIndex].builtinCode==tf.BuiltinOperator.CONV_2D),None)
    logits=int(a.operators[conv].outputs[0]);assert list(a.tensors[logits].shape)==[1,1,W,22]
    mask=next(int(op.outputs[0]) for op in a.operators if base.operatorCodes[op.opcodeIndex].builtinCode==tf.BuiltinOperator.RESHAPE and list(a.tensors[op.outputs[0]].shape)==[1,1,W,1])
    m=onnx.load(ROOT/'models/kokoro-v1.0/onnx/model.onnx')
    names=['decoder.decoder.generator.stft.istft.stft.'+s for s in ('inverse_basis','window_sum')]
    basis,env=[nh.to_array(next(v for v in m.graph.initializer if v.name==key)) for key in names]
    assert basis.shape==(22,1,20) and env.shape==(20,)
    g=Graph();shape=[1,1,W,11]
    raw=g.tensor('wave_projection',[1,1,W,22]);valid=g.tensor('valid_frames',[1,1,W,1])
    def const(x):return g.const('wval/'+str(x),np.float32(x))
    def op(k,x,y):return g.op(k,[x,y],shape,None if k in ('MINIMUM','MAXIMUM') else k.title())
    def mul(x,y):return op('MUL',x,y)
    def add(x,y):return op('ADD',x,y)
    def poly(x,coef):
        x2=mul(x,x);y=const(coef[-1])
        for v in coef[-2::-1]:y=add(mul(y,x2),const(v))
        return y
    logmag,theta=[g.op('SLICE',[raw,g.int_const([0,0,0,i]),g.int_const(shape)],shape,'Slice') for i in (0,11)]
    mag=g.op('EXP',[logmag],shape)
    # Mirroring about any odd multiple of pi/2 preserves the SIGNED sine.
    # Bound only the far tail; measured fixture ranges and sample errors are reported separately.
    z=theta
    for k in (33,17,9,5,3,1):
        z=op('MINIMUM',z,op('SUB',const(k*np.pi),z))
        z=op('MAXIMUM',z,op('SUB',const(-k*np.pi),z))
    # Out-of-calibration logits must not extrapolate a ninth-order polynomial.
    z=op('MAXIMUM',const(-np.pi/2),op('MINIMUM',z,const(np.pi/2)))
    phase=mul(z,poly(z,[1,-1/6,1/120,-1/5040,1/362880]))
    real=mul(mag,poly(phase,[1,-1/2,1/24,-1/720,1/40320]))
    imag=mul(mag,mul(phase,poly(phase,[1,-1/6,1/120,-1/5040])))
    both=g.op('CONCATENATION',[real,imag],[1,1,W,22],'Concatenation',Axis=3)
    both=g.op('MUL',[both,valid],[1,1,W,22],'Mul')
    padded=g.op('PAD',[both,g.int_const([[0,0],[0,0],[1,1],[0,0]])],[1,1,W+2,22],'Pad')
    w=basis[:,0,:].reshape(22,4,5)[:,::-1,:].transpose(2,1,0)[:,None,:,:].copy()
    shape_out=[1,1,W-1,5]
    wave=g.op('CONV_2D',[padded,g.const('inverse_basis',w),g.const('zero_bias',np.zeros(5,np.float32))],shape_out,'Conv2D',
        Padding=tf.Padding.VALID,StrideH=1,StrideW=1,DilationHFactor=1,DilationWFactor=1)
    # Original ScatterND divides only the first 20 samples by a fixed envelope.
    # The first ten are later discarded; the remaining samples use a scale of 4.
    scale=np.full((1,1,W-1,5),4,np.float32);scale.reshape(-1)[:10]/=env[10:]
    wave=g.op('MUL',[wave,g.const('wave_scale',scale)],shape_out,'Mul')
    half=a.tensors[a.inputs[0]].type==tf.TensorType.FLOAT16
    tail=unpack(g.finish([raw,valid],wave))
    if half:
        sub=tail.subgraphs[0];idx=sub.outputs[0];t=deepcopy(sub.tensors[idx]);t.name=b'pcm_half';t.type=tf.TensorType.FLOAT16
        sub.tensors.append(t);out=len(sub.tensors)-1
        code=S.OperatorCodeT();code.builtinCode=code.deprecatedBuiltinCode=tf.BuiltinOperator.CAST
        co=S.CastOptionsT();co.inDataType=tf.TensorType.FLOAT32;co.outDataType=tf.TensorType.FLOAT16
        operation=S.OperatorT();operation.opcodeIndex=len(tail.operatorCodes);operation.inputs=[idx];operation.outputs=[out]
        operation.builtinOptionsType=tf.BuiltinOptions.CastOptions;operation.builtinOptions=co
        tail.operatorCodes.append(code);sub.operators.append(operation);sub.outputs=np.array([out],np.int32)
    dest.parent.mkdir(exist_ok=True,parents=True);dest.write_bytes(attach(base,tail,[logits,mask],conv))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('cap',type=int);p.add_argument('source',type=Path);p.add_argument('dest',type=Path)
    a=p.parse_args();build(a.cap,a.source,a.dest)


