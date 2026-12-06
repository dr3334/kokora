"""Rewrite only Kokoro's STFT20 -> Transpose -> Gather(real/imag), preserving transforms."""
import numpy as np
import onnx
from onnx import helper as h, numpy_helper as nh, TensorProto as T

DOMAIN="org.kokora.cpu"

def rewrite_parallel_stft(model):
    """Mutate and return model. Preserve dynamic lengths and the original window."""
    def locate(g, enclosing):
        visible={**enclosing,**{v.name:v for v in g.initializer}}
        for n in g.node:
            if n.op_type=="STFT" and not n.domain:
                yield g,n,visible
            for a in n.attribute:
                if a.type==a.GRAPH:
                    yield from locate(a.g,visible)
                elif a.type==a.GRAPHS:
                    for subgraph in a.graphs: yield from locate(subgraph,visible)
    hits=list(locate(model.graph,{}))
    if len(hits)!=1: raise ValueError(f"expected exactly one STFT, got {len(hits)}")
    g,st,by_name=hits[0]
    # No rewiring unless dimensions, FFT convention and consumers are the supported contract.
    attrs={v.name:h.get_attribute_value(v) for v in st.attribute}
    step,window,nfft=[by_name[n] for n in st.input[1:]]
    if int(nh.to_array(step))!=5 or int(nh.to_array(nfft))!=20 or nh.to_array(window).shape!=(20,) or attrs.get("onesided",1)!=1:
        raise ValueError("expected one-sided 20-point STFT, hop 5")
    use=lambda x:[n for n in g.node if x in n.input]
    tr,=use(st.output[0])
    reality=use(tr.output[0])
    if tr.op_type!="Transpose" or {v.name:h.get_attribute_value(v) for v in tr.attribute}.get("perm")!=[0,2,1,3]:
        raise ValueError("unexpected STFT output layout")
    if len(reality)!=2 or any(n.op_type!="Gather" or {v.name:h.get_attribute_value(v) for v in n.attribute}.get("axis",0) not in (-1,3) for n in reality):
        raise ValueError("expected real/imag gathers")
    reality.sort(key=lambda n:int(nh.to_array(by_name[n.input[1]])))
    if [int(nh.to_array(by_name[n.input[1]])) for n in reality]!=[0,1]:
        raise ValueError("expected both real and imaginary values")
    inf=lambda name,sh:h.make_tensor_value_info(name,T.FLOAT,sh)
    single=onnx.NodeProto(); single.CopyFrom(st); single.input[0]="x"; single.output[0]="y"
    sub=h.make_model(h.make_graph([single],"original_stft",[inf("x",[1,"sample"])],
          [inf("y",[1,"frame",11,2])],[step,window,nfft]),
          opset_imports=[x for x in model.opset_import if x.domain==""])
    sub.ir_version=model.ir_version
    op=h.make_node("ParallelStft20",[st.input[0]],[n.output[0] for n in reality],
                   name="ParallelStft20",domain=DOMAIN,model_proto=sub.SerializeToString())
    omit={tr.name,*(a.name for a in reality)}
    nodes=[op if n.name==st.name else n for n in g.node if n.name not in omit]
    del g.node[:];g.node.extend(nodes)
    if not any(v.domain==DOMAIN for v in model.opset_import):
        model.opset_import.append(h.make_opsetid(DOMAIN,1))
    return model
