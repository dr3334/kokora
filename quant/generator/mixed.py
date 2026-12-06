"""Make *actual integer* affine kernels in an otherwise floating-point generator.

Use min-max calibration from separate utterances; every converted affine has
INT8 activation and per-output-channel INT8 weight, INT32 bias and INT8 output.
"""
from collections import Counter
from copy import copy
import json
from pathlib import Path
import re
import sys
import flatbuffers
import numpy as np
from ai_edge_litert import schema_py_generated as f

HERE=Path(__file__).resolve().parent
B=f.BuiltinOperator;T=f.TensorType
TYPES={v:k for k,v in vars(T).items() if isinstance(v,int)}
OPS={v:k for k,v in vars(B).items() if isinstance(v,int)}

def read(path):
    return f.ModelT.InitFromObj(f.Model.GetRootAsModel(Path(path).read_bytes(),0))

def audit(model):
    g=model.subgraphs[0]; active=Counter();aff=Counter();wbytes=Counter()
    counts=Counter()
    for o in g.operators:
        op=OPS[model.operatorCodes[o.opcodeIndex].builtinCode]
        in_types=[TYPES[g.tensors[i].type] for i in o.inputs if i>=0]
        out_types=[TYPES[g.tensors[i].type] for i in o.outputs]
        counts[op+":"+','.join(in_types)+"->"+','.join(out_types)]+=1
        active.update(out_types)
        if op in ("CONV_2D","FULLY_CONNECTED","TRANSPOSE_CONV"):
            w=g.tensors[o.inputs[1]]
            key=op+":"+TYPES[w.type];aff[key]+=1
            wbytes[TYPES[w.type]]+=len(model.buffers[w.buffer].data)
    return dict(activation_outputs=active,affines=aff,affine_weight_bytes=wbytes,ops=counts,
                inputs=[TYPES[g.tensors[int(i)].type] for i in g.inputs],outputs=[TYPES[g.tensors[int(i)].type] for i in g.outputs])

GROUPS={"affine":".*","conv":"^(?!.*fc\\.weight).*$","early":"resblocks\\.[012]/","late":"resblocks\\.[345]/","noise":"noise_res","r5":"resblocks\\.5/","r2":"resblocks\\.2/","fc":"fc\\.weight","ups":"^/decoder/decoder/generator/Mul(_1)?_output_0\\.ohwi"}

GROUPS.update(fc_t=GROUPS["fc"], affine_t=".*", conv_only="(?:resblocks|noise_res|noise_convs)", noise0=r"noise_res\.0/", r0=r"resblocks\.0/",
              fc_noise=r"noise_res.*fc\.weight", fc_noise0=r"noise_res\.0\..*fc\.weight", fc_noise1=r"noise_res\.1\..*fc\.weight", fc_early=r"resblocks\.[012].*fc\.weight",
              fc_late=r"resblocks\.[345].*fc\.weight",
              r1=r"resblocks\.1/", r3=r"resblocks\.3/", r4=r"resblocks\.4/")
def make(name):
    m=read(HERE/"calibrated.tflite");g=m.subgraphs[0]
    bycode={(c.builtinCode,c.version):i for i,c in enumerate(m.operatorCodes)}
    def opcode(code,version=1):
        if (code,version) not in bycode:
            bycode[code,version]=len(m.operatorCodes)
            m.operatorCodes.append(f.OperatorCodeT(deprecatedBuiltinCode=min(127,code),builtinCode=code,version=version))
        return bycode[code,version]
    def real_quant(idx):
        t=g.tensors[idx]
        qp=t.quantization
        if qp is None or qp.min is None:raise ValueError(t.name)
        lo=min(0.,float(qp.min[0]));hi=max(0.,float(qp.max[0]))
        step=np.float32(max(hi-lo,1e-10)/255)
        zero=int(np.clip(np.rint(-128-lo/step),-128,127))
        return f.QuantizationParametersT(scale=[step],zeroPoint=[zero],quantizedDimension=0)
    def new_tensor(idx,dtype,qp):
        t=copy(g.tensors[idx]);t.type=dtype;t.quantization=qp;t.name=t.name+b"_q";t.buffer=0
        g.tensors.append(t);return len(g.tensors)-1
    def convert_buffer(idx,values,dtype,qp):
        t=g.tensors[idx];t.type=dtype;t.quantization=qp
        m.buffers[t.buffer].data=np.frombuffer(values.tobytes(),np.uint8)
    new=[];changed=[]
    for o in g.operators:
        typ=m.operatorCodes[o.opcodeIndex].builtinCode
        if typ not in (B.CONV_2D,B.TRANSPOSE_CONV,B.FULLY_CONNECTED) or not re.search(GROUPS[name],g.tensors[o.inputs[1]].name.decode()):
            new.append(o);continue
        act_pos=2 if typ==B.TRANSPOSE_CONV else 0; bias_pos=3 if typ==B.TRANSPOSE_CONV else 2
        a=int(o.inputs[act_pos]);widx=int(o.inputs[1]);bi=int(o.inputs[bias_pos]);y=int(o.outputs[0])
        aq=real_quant(a);yq=real_quant(y)
        qx=new_tensor(a,T.INT8,aq);qy=new_tensor(y,T.INT8,yq)
        wt=g.tensors[widx];bt=g.tensors[bi];changed.append(wt.name.decode())
        w=np.frombuffer(m.buffers[wt.buffer].data,"<f4").reshape(wt.shape)
        bias=np.frombuffer(m.buffers[bt.buffer].data,"<f4")
        # Affine symmetric scale per output axis, and INT32 bias in accumulator units.
        sw=np.maximum(np.max(np.abs(w),axis=tuple(range(1,w.ndim)))/127,1e-15).astype("<f4")
        fc_scalar=typ==B.FULLY_CONNECTED and name not in ("affine","fc")
        if fc_scalar: sw=np.array([sw.max()],dtype="<f4")
        ws=sw.reshape((-1,)+(1,)*(w.ndim-1));qw=np.rint(w/ws).clip(-127,127).astype("i1")
        bscale=(aq.scale[0]*sw).astype("<f4");q_bias=np.rint(bias/bscale)
        if (np.abs(q_bias)>2**31-1).any():raise ValueError(f"bias overflow {wt.name}")
        convert_buffer(widx,qw,T.INT8,f.QuantizationParametersT(scale=sw,zeroPoint=np.zeros(len(sw),np.int64),quantizedDimension=0))
        convert_buffer(bi,q_bias.astype("<i4"),T.INT32,f.QuantizationParametersT(scale=bscale,zeroPoint=np.zeros(len(sw),np.int64),quantizedDimension=0))
        o.inputs=np.array(o.inputs);o.outputs=np.array(o.outputs)
        o.inputs[act_pos]=qx;o.outputs[0]=qy;o.opcodeIndex=opcode(typ, {B.CONV_2D:3,B.TRANSPOSE_CONV:3,B.FULLY_CONNECTED:4 if fc_scalar else 12}[typ])
        new.extend([f.OperatorT(opcodeIndex=opcode(B.QUANTIZE),inputs=[a],outputs=[qx]),o,
                    f.OperatorT(opcodeIndex=opcode(B.DEQUANTIZE,2),inputs=[qy],outputs=[y])])
    g.operators=new
    b=flatbuffers.Builder(1024);off=m.Pack(b);b.Finish(off,file_identifier=b"TFL3")
    d=HERE/name;d.mkdir(exist_ok=True);(d/"model.tflite").write_bytes(b.Output())
    (d/"audit.json").write_text(json.dumps(audit(m),indent=2));(d/"quantized_weights.json").write_text(json.dumps(changed,indent=2))
    print(name,len(changed),len(b.Output()),flush=True)
if __name__=="__main__":
    for name in sys.argv[1:]:
        if name in GROUPS: make(name)
        else:
            path=HERE/(name+".tflite")
            if path.is_file():(HERE/(name+".audit.json")).write_text(json.dumps(audit(read(path)),indent=2))


