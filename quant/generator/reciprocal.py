"""Integer-friendly exact FP32 rewrite: a/sqrt(b) -> a*rsqrt(b), x/3 -> x*(1/3)."""
import flatbuffers
import numpy as np
from mixed import *
m=read(HERE.parents[1]/"vocoder/bucket-fold/late.tflite");g=m.subgraphs[0]
producer={j:o for o in g.operators for j in o.outputs}
counts=Counter(j for o in g.operators for j in o.inputs)
def opcode(code):
    for i,c in enumerate(m.operatorCodes):
        if c.builtinCode==code:return i
    m.operatorCodes.append(f.OperatorCodeT(deprecatedBuiltinCode=min(code,127),builtinCode=code,version=1))
    return len(m.operatorCodes)-1
n_sqrt=n_c=0; inv={}
for op in g.operators:
    if m.operatorCodes[op.opcodeIndex].builtinCode!=B.DIV:continue
    rhs=int(op.inputs[1]);t=g.tensors[rhs]
    if rhs in producer:
        prod=producer[rhs]
        assert counts[rhs]==1 and m.operatorCodes[prod.opcodeIndex].builtinCode==B.SQRT
        prod.opcodeIndex=opcode(B.RSQRT);n_sqrt+=1
    else:
        if rhs not in inv:
            w=np.frombuffer(m.buffers[t.buffer].data,'<f4');assert (w!=0).all()
            nt=copy(t);nt.buffer=len(m.buffers);nt.name=t.name+b"_recip"
            m.buffers.append(f.BufferT(data=np.frombuffer((1/w).astype("<f4").tobytes(),np.uint8)))
            inv[rhs]=len(g.tensors);g.tensors.append(nt)
        op.inputs=np.array(op.inputs);op.inputs[1]=inv[rhs];n_c+=1
    op.opcodeIndex=opcode(B.MUL);op.builtinOptionsType=f.BuiltinOptions.MulOptions;op.builtinOptions=f.MulOptionsT()
used=sorted({o.opcodeIndex for o in g.operators}); m.operatorCodes=[m.operatorCodes[i] for i in used]
for op in g.operators: op.opcodeIndex=used.index(op.opcodeIndex)
b=flatbuffers.Builder(1024);b.Finish(m.Pack(b),file_identifier=b"TFL3")
(HERE/"reciprocal.tflite").write_bytes(b.Output());print("div->mul",n_sqrt,n_c)

