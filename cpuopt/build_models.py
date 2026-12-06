"""Prepare fixed DLA feasibility probe and a dynamic phase-preserving CPU replacement."""
import argparse
from pathlib import Path
import sys
import numpy as np
import onnx
from onnx import helper as h, numpy_helper as nh, TensorProto as T

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'encoder'))
from tflite_graph import Graph
import tflite as tf

def build(src, dest):
    m=onnx.load(src)
    g=m.graph
    st,=[n for n in g.node if n.op_type=='STFT']
    init={v.name:nh.to_array(v) for v in g.initializer if v.name in st.input[1:]}
    step,win,k=[init[v] for v in st.input[1:]]
    assert k==20 and step==5 and win.shape==(20,) and st.attribute[0].i==1
    for d in ('npu65','parallel'): (dest/d).mkdir(exist_ok=True,parents=True)
    # Diagnostic only. Pack 5 adjacent signal samples into channels to avoid strided MDLA conv.
    nframe=7801
    signal=(nframe-1)*5+20
    phase=-2*np.pi*np.outer(np.arange(11),np.arange(20))/20
    rows=np.stack([np.cos(phase),np.sin(phase)],axis=1)
    rows[np.abs(rows)<1e-12]=0
    weights=(rows*win).astype('float32').reshape(22,1,4,5)
    dl=Graph(); raw=dl.tensor('source',[1,1,signal//5,5])
    out=dl.op('CONV_2D',[raw,dl.const('dft',weights),dl.const('zero',np.zeros(22,np.float32))],
              [1,1,nframe,22],'Conv2D',Padding=tf.Padding.VALID,StrideH=1,StrideW=1,
              DilationHFactor=1,DilationWFactor=1)
    (dest/'npu65'/'stft.tflite').write_bytes(dl.finish(raw,out))
    idx=next(i for i,n in enumerate(g.node) if n is st)
    old=onnx.NodeProto(); old.CopyFrom(st)
    g.node[idx].CopyFrom(h.make_node('NeuronRun',[st.input[0]],st.output,name='NPU/STFT20',
      domain='org.kokora.neuron',archive='stft.dla',in_shape_0=[1,signal],out_shape=[1,nframe,11,2]))
    onnx.save(m,dest/'npu65'/'bucket.onnx')
    g.node[idx].CopyFrom(old)
    from rewrite import rewrite_parallel_stft
    rewrite_parallel_stft(m)
    onnx.save(m,dest/'parallel'/'bucket.onnx')

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--source',type=Path,default=ROOT/'hybrid/build/bucket.onnx')
    ap.add_argument('--out',type=Path,default=ROOT/'cpuopt/build')
    a=ap.parse_args();build(a.source,a.out)
