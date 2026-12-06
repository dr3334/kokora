"""DFT20 with real convolutions; diagnostic candidate, validate phase-sensitive downstream."""
import numpy as np
import onnx
from onnx import helper as h, numpy_helper as nh

def rewrite(m):
    g=m.graph
    n,= [v for v in g.node if v.op_type=="STFT"]
    source=n.input[0]
    params={v.name:nh.to_array(v) for v in g.initializer if v.name in n.input[1:]}
    step,window,N=(params[k] for k in n.input[1:])
    if N!=20 or step!=5 or window.shape!=(20,) or h.get_attribute_value(n.attribute[0])!=1:
        raise ValueError("Not Kokoro's one-sided 20-point real transform")
    consumers=lambda name: [v for v in g.node if name in v.input]
    t,=consumers(n.output[0]); parts=consumers(t.output[0])
    if t.op_type!='Transpose' or len(parts)!=2:raise ValueError("Unexpected STFT output layout")
    init={v.name:v for v in g.initializer}
    new=[h.make_node('Unsqueeze',[source,'dft20/axis'],['dft20/input'],name='DFT20/input')]
    g.initializer.append(nh.from_array(np.array([1],np.int64),'dft20/axis'))
    phase=-2*np.pi*np.outer(np.arange(11),np.arange(20))/20
    for v in parts:
        k=int(nh.to_array(init[v.input[1]]))
        if v.op_type!='Gather' or k not in (0,1):raise ValueError("Unexpected real/imag selector")
        weight='dft20/'+['real','imag'][k]
        w=(np.cos(phase) if k==0 else np.sin(phase))*window
        w[np.abs(w)<1e-12]=0
        g.initializer.append(nh.from_array(w[:,None,:].astype('float32'),weight))
        new.append(h.make_node('Conv',['dft20/input',weight],v.output,strides=[5],name=weight+'/conv'))
    drop={id(v) for v in [t,*parts]}
    nodes=[]
    for v in g.node:
        if v is n: nodes.extend(new)
        elif id(v) not in drop: nodes.append(v)
    del g.node[:];g.node.extend(nodes)
    return m
if __name__=='__main__':
    import sys
    onnx.save(rewrite(onnx.load(sys.argv[1])),sys.argv[2])
