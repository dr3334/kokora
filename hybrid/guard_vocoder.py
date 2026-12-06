"""Put the static vocoder in a guarded ONNX If; other shapes/styles use the original nodes."""
import argparse
import json
from pathlib import Path
import numpy as np
import onnx
from onnx import helper as h, numpy_helper as nh, TensorProto as T

def guard(model, directory, bind_style=True, bucket_min=None, capacities=(65,), named=False, half_caps=(), pcm_caps=(), packed=False):
    d=Path(directory)
    spec=json.loads((d/"reference.json").read_text())
    members=set(json.loads((d/"onnx_nodes.json").read_text()))
    g=model.graph
    end=spec["output"]
    inputs=spec["inputs"] if "inputs" in spec else [spec["input"]]
    shapes=spec["input_shapes"] if "input_shapes" in spec else [spec["shape_in"]]
    if len(inputs)!=len(shapes): raise ValueError("Missing NPU input shape")
    public_shape=[1,None] if pcm_caps else [1,spec["shape_out"][1],None]
    spectral_end=end
    cpu_tail=[]
    if pcm_caps:
        if bucket_min is None:raise ValueError("PCM fusion needs temporal masks")
        if not set(pcm_caps)<=set(capacities):raise ValueError("PCM capacity is not deployed")
        need={"waveform"}
        for n in reversed(g.node):
            if end in n.output:continue
            if need.intersection(n.output):
                cpu_tail.append(n);members.add(n.name);need.update(n.input)
        cpu_tail.reverse()
        if end not in need:raise ValueError("No dependency on the calibrated spectral output")
        end="waveform"
    region=[n for n in g.node if n.name in members]
    produced={x for n in region for x in n.output if x}
    external={x for n in g.node if n.name not in members for x in n.input} | {o.name for o in g.output}
    if len(region)!=len(members) or produced & external != {end} or region[-1].output[0]!=end:
        raise ValueError("Cut is not a single-output region")
    prefix="kokora_late/"
    def const(n,a):
        g.initializer.append(nh.from_array(np.array(a),prefix+n))
        return prefix+n
    def op(kind, ins, out, **attrs):
        return h.make_node(kind,ins,[prefix+out],name=prefix+out,**attrs)
    smaller=[]
    if bucket_min is not None:
        from bucket import bucket_branch
        if len(inputs)!=3 or bind_style: raise ValueError("Bucket needs the three dynamic-style generator inputs")
        if not capacities or sorted(set(capacities))!=list(capacities) or not 1<=bucket_min<=capacities[0]:
            raise ValueError("Capacities must be positive and strictly ascending")
        checks=[]
        for cap in capacities:
            archive=f"generator_{cap}.dla" if named or len(capacities)>1 else "bucket.dla"
            items,cond,hw=bucket_branch(inputs,const,bucket_min,cap,archive,cap in half_caps,cap in pcm_caps,packed)
            if pcm_caps and cap not in pcm_caps:
                # All If arms must return PCM. Reuse the original inverse transform
                # on CPU for capacities where the fused device tail was slower.
                rename={spectral_end:hw.output[0].name}
                for src in cpu_tail:
                    node=onnx.NodeProto();node.CopyFrom(src)
                    tag=f"kokora_bucket_{cap}/cpu_tail/"
                    node.name=tag+src.name
                    for i,x in enumerate(src.input):node.input[i]=rename.get(x,x)
                    for i,x in enumerate(src.output):
                        if x:rename[x]=tag+x;node.output[i]=rename[x]
                    hw.node.append(node)
                del hw.output[:]
                hw.output.append(h.make_tensor_value_info(rename[end],T.FLOAT,public_shape))
            checks.extend(items)
            if cap!=capacities[-1]: smaller.append((cap,cond,hw))
    else:
        checks=[]
        cond=None
        for i,(value,expected) in enumerate(zip(inputs,shapes)):
            base=f"input_{i}_"
            got,eq,ints,minimum,valid=[base+s for s in ("shape","eq","int","min","ok")]
            shape=const(base+"expected",np.array(expected,np.int64))
            checks+= [op('Shape',[value],got),op('Equal',[prefix+got,shape],eq),
                      op('Cast',[prefix+eq],ints,to=T.INT32),
                      op('ReduceMin',[prefix+ints],minimum,keepdims=0),
                      op('Cast',[prefix+minimum],valid,to=T.BOOL)]
            if cond:
                checks.append(op("And",[cond,prefix+valid],base+"combined"))
                cond=prefix+base+"combined"
            else: cond=prefix+valid
        if bind_style:
            style=np.fromfile(d/"fixed_style.f32",dtype='<f4').reshape(1,256)
            checks.extend([op('Equal',['style',const('style',style)],'style_eq'),
                           op('Cast',[prefix+'style_eq'],'style_int',to=T.INT32),
                           op('ReduceMin',[prefix+'style_int'],'style_all',keepdims=0),
                           op('Cast',[prefix+'style_all'],'ok_style',to=T.BOOL),
                           op('And',[cond,prefix+'ok_style'],'ok')])
            cond=prefix+"ok"
        attrs=dict(archive="vocoder.dla" if not bind_style else "late-vocoder.dla",out_shape=spec["shape_out"],
                   **{f"in_shape_{i}":v for i,v in enumerate(shapes)})
        kernel=op("NeuronRun" if len(inputs)==1 else f"NeuronRun{len(inputs)}",inputs,"hw_result",
                  domain="org.kokora.neuron",**attrs)
        hw=h.make_graph([kernel],"late_hw",[],[h.make_tensor_value_info(kernel.output[0],T.FLOAT,spec["shape_out"])])
    # Branch-local copies must not redefine outer-scope value names (ONNX SSA).
    suffix='/cpu_fallback'
    def local(x): return x+suffix if x in produced else x
    fallback=[]
    for node in region:
        n=onnx.NodeProto(); n.CopyFrom(node)
        for i,x in enumerate(n.input): n.input[i]=local(x)
        for i,x in enumerate(n.output): n.output[i]=local(x)
        fallback.append(n)
    out_info=h.make_tensor_value_info(end+suffix,T.FLOAT,public_shape)
    cpu=h.make_graph(fallback,"late_cpu",[],[out_info])
    # Use the smallest fitting archive. Only the selected branch runs.
    if smaller:
        for cap,ok,small in reversed(smaller):
            choice=f"kokora_bucket_{cap}/chosen"
            select=h.make_node("If",[ok],[choice],name=choice,then_branch=small,else_branch=hw)
            hw=h.make_graph([select],choice,[],[h.make_tensor_value_info(choice,T.FLOAT,public_shape)])
    guarded=h.make_node('If',[cond],[end],name='choose_late_backend',then_branch=hw,else_branch=cpu)
    nodes=[]
    for n in g.node:
        if n is region[-1]: nodes.extend(checks+[guarded])
        elif n.name not in members: nodes.append(n)
    del g.node[:];g.node.extend(nodes)
    infos=[v for v in g.value_info if v.name not in produced or v.name==end]
    del g.value_info[:];g.value_info.extend(infos)
    if not any(s.domain=="org.kokora.neuron" for s in model.opset_import):
        model.opset_import.append(h.make_opsetid("org.kokora.neuron",1))
    return model
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ["source","region","output"]:p.add_argument(arg)
    p.add_argument("--dynamic-style",action="store_true")
    p.add_argument("--bucket-min",type=int,help="Use masked generator from this valid duration (1..65)")
    p.add_argument("--capacities",type=int,nargs="+",default=[65])
    p.add_argument("--named-archives",action="store_true",help="Load generator_N.dla for each capacity")
    p.add_argument("--fp16-buckets",type=int,nargs="*",default=[])
    args=p.parse_args()
    m=guard(onnx.load(args.source),args.region,not args.dynamic_style,args.bucket_min,args.capacities,args.named_archives,args.fp16_buckets)
    onnx.checker.check_model(m);onnx.save(m,args.output)
