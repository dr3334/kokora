"""Reuse the arm64-prepacked prefix and the existing validated Smart selector."""
from pathlib import Path
import argparse

import numpy as np
import onnx
from onnx import numpy_helper as nh, helper as h

HERE = Path(__file__).resolve().parent


def walk(graph):
    for n in graph.node:
        yield n
        for attr in n.attribute:
            if attr.type == attr.GRAPH:
                yield from walk(attr.g)


def fft(m):
    st, = (n for n in walk(m.graph) if n.domain=="org.kokora.cpu" and n.op_type=="ParallelStft20")
    proto, = st.attribute
    g = onnx.load_model_from_string(proto.s).graph
    op, = g.node
    weights = {x.name:nh.to_array(x) for x in g.initializer}
    hop, w, length = (weights[x] for x in op.input[1:])
    if (op.op_type!="STFT" or int(hop)!=5 or int(length)!=20 or w.shape!=(20,)
            or any(a.name!="onesided" or a.i!=1 for a in op.attribute)):
        raise ValueError("Only the one-sided 20 point STFT with hop 5 is supported")
    st.CopyFrom(h.make_node("Bluestein20",st.input,st.output,domain=st.domain,
                            name="Bluestein20",window=w.tolist()))


def overlap(model):
    """Replace the validated v1.1 spectrum-to-waveform branches, retaining PCM65."""
    g=model.graph
    inputs={v.name:nh.to_array(v) for v in g.initializer}
    base="decoder.decoder.generator.stft.istft.stft."
    basis,win=inputs[base+"inverse_basis"],inputs[base+"window_sum"]
    if basis.shape!=(22,1,20) or win.shape!=(20,):
        raise ValueError("Unsupported overlap-add coefficients")
    def visit(graph):
        if graph.node and graph.node[0].op_type.startswith("NeuronRunMasks"):
            raw=graph.node[0]
            cap=next(a.i for a in raw.attribute if a.name=="capacity")
            if cap==65:
                return
            half=raw.op_type.endswith("Fp16")
            conv,=(n for n in graph.node if n.op_type=="ConvTranspose")
            config={a.name:h.get_attribute_value(a) for a in conv.attribute}
            if (config!={"dilations":[1],"group":1,"kernel_shape":[20],"pads":[0,0],"strides":[5]}
                    or conv.input[1]!=base+"inverse_basis" or len(graph.node)!=48+half
                    or graph.node[2].op_type!="Slice" or graph.node[2].input[2]!=graph.node[1].output[0]
                    or graph.node[1].op_type!="Unsqueeze"):
                raise ValueError(f"Unexpected iSTFT: D{cap}")
            const=lambda tag:inputs[next(n.input[1] for n in graph.node if n.name.endswith("/stft/"+tag))].item()
            if const("Mul_4")!=4 or const("Slice_3")!=10 or const("Slice_4")!=0:
                raise ValueError("Unexpected gain/crop")
            crop,=(n for n in graph.node if n.name.endswith("/stft/Slice_4"))
            if int(inputs[crop.input[2]].item())!=-10:
                raise ValueError("Unexpected right crop")
            op=h.make_node("Overlap20Fp16" if half else "Overlap20",
                           [raw.output[0],graph.node[1].input[0]],[graph.output[0].name],
                           domain="org.kokora.cpu",name=f"Overlap20_{cap}",
                           basis=basis.ravel().tolist(),envelope=win.tolist())
            del graph.node[1:]
            del graph.value_info[:]
            graph.node.append(op)
            return
        for n in graph.node:
            for a in n.attribute:
                if a.type==a.GRAPH:
                    visit(a.g)
    visit(g)
    used={x for n in walk(g) for x in n.input}
    for i in reversed(range(len(g.initializer))):
        if g.initializer[i].name not in used:
            del g.initializer[i]
    onnx.checker.check_model(model)


def uniform(model,caps,*,chain=False,bank=False,exact=()):
    """A single overlap-add for a set of all-spectrum, half-precision archives."""
    from onnx import TensorProto as T
    if (not caps or caps!=sorted(set(caps)) or caps[0]<1 or
            not (caps[-1]==200 or (bank and caps[-3:]==[200,216,240]))):
        raise ValueError(caps)
    if exact and (not bank or list(exact)!=sorted(set(exact)) or exact[0]<1 or exact[-1]>200):
        raise ValueError(exact)
    g=model.graph
    kernel=next(n for n in walk(g) if n.op_type=="NeuronDecoderFp16")
    overlap=next(n for n in walk(g) if n.op_type=="Overlap20Fp16")
    gain=g.node[-1]
    if gain.name!="zh11/match_official_istft_gain" or g.input[0].type.tensor_type.shape.dim[1].dim_value!=514:
        raise ValueError("Expected the acoustic decoder and official gain")
    params={a.name:h.get_attribute_value(a) for a in overlap.attribute}
    gain_weight,=(t for t in g.initializer if t.name==gain.input[1])
    ports=[p.name for p in g.input]
    if ports!=list(kernel.input):
        raise ValueError("Decoder ABI changed")
    def scalar(value,name):
        return nh.from_array(np.array(value,np.int64),name)
    weights=[gain_weight,scalar(2,"time_axis")]
    root=[]
    for v,k in zip(ports,["duration","stft_frames"]):
        if bank and k=="duration":
            continue
        root.extend([h.make_node("Shape",[v],[k+"_shape"]),
                     h.make_node("Gather",[k+"_shape","time_axis"],[k])])
    def choose(lo,hi):
        if lo==hi:
            c=caps[lo]
            name=f"raw_{c}"
            node=h.make_node(kernel.op_type,ports,[name],domain=kernel.domain,name=name,
                             archive=f"generator_{c}.dla",capacity=c,out_shape=[1,22,120*c+1])
            return [node],h.make_tensor_value_info(name,T.FLOAT16,[1,22,120*c+1])
        # ORT resolves every nested branch when loading the model. Keep
        # depth logarithmic instead of adding one level per capacity.
        mid=lo if chain else (lo+hi)//2
        c=caps[mid]
        axis=f"cap_{c}"
        weights.append(scalar(c,axis))
        left,x=choose(lo,mid)
        right,y=choose(mid+1,hi)
        selected=f"spectrum_{c}"
        test=h.make_node("LessOrEqual",["duration",axis],[f"fits_{c}"])
        pick=h.make_node("If",test.output,[selected],name=f"select_{c}",
                         then_branch=h.make_graph(left,f"yes_{c}",[],[x]),
                         else_branch=h.make_graph(right,f"no_{c}",[],[y]))
        return [test,pick],h.make_tensor_value_info(selected,T.FLOAT16,[1,22,None])
    if bank:
        spectrum="spectrum"
        root.append(h.make_node("NeuronDecoderBankFp16",ports,[spectrum],domain=kernel.domain,name="dispatch"))
    else:
        nodes,spec=choose(0,len(caps)-1)
        root.extend(nodes)
        spectrum=spec.name
    root.extend([h.make_node(overlap.op_type,[spectrum,"stft_frames"],[gain.input[0]],
                             domain=overlap.domain,name="istft20",**params),gain])
    g.CopyFrom(h.make_graph(root,"zh11_uniform",list(g.input),list(g.output),weights))
    props={"zh11.capacities":" ".join(map(str,caps))}
    if exact:
        props["zh11.exact"]=" ".join(map(str,exact))
    h.set_model_props(model,props)
    onnx.checker.check_model(model)


def save(model,path):
    with path.open("xb") as f:
        f.write(model.SerializeToString())


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("src",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--fft",action="store_true")
    p.add_argument("--caps",action="store_true")
    p.add_argument("--ports",action="store_true")
    p.add_argument("--overlap",action="store_true")
    p.add_argument("--weights",type=Path,help="NP7 extract-shared output")
    p.add_argument("--uniform",type=int,nargs="+",help="Use only decoder spectral F16 capacities")
    p.add_argument("--chain",action="store_true",help="Reproduce the earlier linear If chain")
    p.add_argument("--bank",action="store_true",help="Use the same native plan selector as the prefetcher")
    p.add_argument("--exact",type=int,nargs="+",default=[],help="Mask-free plans, for exact frame matches only")
    args=p.parse_args()
    if args.bank and (not args.uniform or args.chain or not args.weights):
        p.error("--bank needs --uniform and --weights and is incompatible with --chain")
    if args.exact and not args.bank:
        p.error("--exact needs --bank")
    model=onnx.load(args.src,load_external_data=False)
    if args.fft:
        fft(model)
    if args.caps:
        caps=sorted(a.i for n in walk(model.graph) if n.op_type.startswith("NeuronRunBucket")
                    for a in n.attribute if a.name=="capacity")
        if len(caps)!=len(set(caps)) or not caps or caps[0]<1 or caps[-1]!=200:
            raise ValueError(caps)
        model.metadata_props.add(key="zh11.capacities",value=" ".join(map(str,caps)))
    if args.ports:
        for n in walk(model.graph):
            if n.domain=="org.kokora.neuron" and n.op_type.startswith("NeuronRunBucket"):
                n.op_type=n.op_type.replace("NeuronRunBucket","NeuronRunMasks")
    if args.overlap:
        overlap(model)
    if args.uniform:
        uniform(model,args.uniform,chain=args.chain,bank=args.bank,exact=args.exact)
    if args.weights:
        if not any(n.op_type.startswith("NeuronDecoder") for n in walk(model.graph)):
            raise ValueError("Expected a decoder tail")
        if any(a.key=="zh11.shared_bytes" for a in model.metadata_props):
            raise ValueError("Shared metadata already present")
        model.metadata_props.add(key="zh11.shared_bytes",value=str(args.weights.stat().st_size))
    save(model,args.out)
