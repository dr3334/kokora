"""Export the real late/fused generator or a masked, variable-time MDLA bucket."""
from pathlib import Path
from functools import lru_cache
import argparse
import json
import sys

import numpy as np
import onnx
from onnx import numpy_helper
import onnxruntime as ort
import tflite as tf
from ai_edge_litert.interpreter import Interpreter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"encoder"))
from tflite_graph import Graph
import bucket

DEST = ROOT/"vocoder"
PREFIX = "/decoder/decoder/generator/"
INPUT = PREFIX + "Add_5_output_0"
OUTPUT = PREFIX + "conv_post/Conv_output_0"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sin", choices=["native", "poly", "fold"], default="native")
    parser.add_argument("--scope", choices=["late","fused","bucket"], default="late")
    parser.add_argument("--half-io",action="store_true",help="FP16 DLA ABI with explicit casts; keep the original ONNX boundary FP32")
    parser.add_argument("--capacity",type=int,default=65)
    parser.add_argument("--fixture",type=Path,default=ROOT/"baseline/fixture",help="folder with input_ids,style,speed as .npy or raw .bin")
    args = parser.parse_args()
    if args.scope != "bucket" and args.capacity != 65: parser.error("capacity applies only to bucket")
    layout=bucket.Layout(args.capacity)
    bound = [INPUT] if args.scope == "late" else [
        "/decoder/decoder/decode.3/Div_4_output_0", PREFIX+"Concat_3_output_0", "/decoder/Slice_output_0"]
    outdir = DEST/(args.scope + "-" + args.sin)
    if args.scope=="bucket" and layout.capacity!=65:
        outdir=DEST/(f"bucket{layout.capacity}-"+args.sin)
    if args.half_io:
        if args.scope!="bucket": parser.error("--half-io requires a bucket")
        outdir=outdir.with_name(outdir.name+"-fp16io")
    outdir.mkdir(exist_ok=True)
    model = onnx.load(ROOT/"models/kokoro-v1.0/onnx/model.onnx")
    graph = model.graph
    weights = {v.name: numpy_helper.to_array(v) for v in graph.initializer}
    info = {v.name:v for v in graph.value_info}
    byout = {x:n for n in graph.node for x in n.output}

    @lru_cache(None)
    def depends(x):
        if x in bound or x in ("input_ids", "style", "speed"): return frozenset([x])
        if x in weights or not x: return frozenset()
        return frozenset().union(*(depends(y) for y in byout[x].input))

    to_do = [OUTPUT]
    active = set()
    style_terms = set()
    while to_do:
        x = to_do.pop()
        if x in bound or not x or x in weights or x in active: continue
        if args.scope == "late" and depends(x) == {"style"}:
            style_terms.add(x)
            continue
        if not depends(x) <= set(bound).union({"style"}):
            raise ValueError(f"Unexpected graph dependency: {x}, {depends(x)}")
        active.add(x)
        to_do += list(byout[x].input)
    outs = [*bound, OUTPUT, *sorted(style_terms)]
    for v in outs: graph.output.append(info[v])
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 4
    session = ort.InferenceSession(model.SerializeToString(), sess_options=opts, providers=["CPUExecutionProvider"])
    def load_input(name):
        file=args.fixture/(name+".npy")
        if file.is_file(): return np.load(file)
        raw=np.fromfile(args.fixture/(name+".bin"),dtype="<i8" if name=="input_ids" else "<f4")
        return raw.reshape(1,-1) if name!="speed" else raw
    feed={s.name:load_input(s.name) for s in session.get_inputs()}
    observed = dict(zip(outs,session.run(outs,feed)))
    valid_refs={k:observed[k] for k in bound}
    if args.scope=="bucket":
        packed=bucket.pack(*(valid_refs[k] for k in bound),capacity=layout.capacity)
        for k,tensor in zip(bound,packed[:3],strict=True): observed[k]=tensor
        observed["bucket_info"]=packed[3]
    for idx, name in enumerate(bound):
        fname = "input.f32" if len(bound) == 1 else f"input{idx}.f32"
        if args.half_io: fname=fname.replace(".f32",".f16")
        observed[name].astype("<f2" if args.half_io else "<f4").tofile(outdir/fname)
    observed[OUTPUT].astype("<f4").tofile(outdir/"reference.f32")
    if args.scope == "late":
        feed["style"].astype("<f4").tofile(outdir/"fixed_style.f32")
    weights.update({v: observed[v] for v in style_terms})
    time = layout.high if args.scope=="bucket" else observed[OUTPUT].shape[2]
    out_shape=[1,observed[OUTPUT].shape[1],time]
    class HalfBoundaryGraph(Graph):
        def tensor(self,name,shape,data=None):
            if name not in [*bound,"bucket_info","physical_output_fp16"]:
                return super().tensor(name,shape,data)
            assert data is None
            self.tensors.append(self.table("Tensor",Shape=self.ints(shape),Type=tf.TensorType.FLOAT16,
                                           Buffer=0,Name=self.b.CreateString(name),HasRank=True))
            return len(self.tensors)-1
    g=HalfBoundaryGraph() if args.half_io else Graph()
    def to_float(idx,shape):
        if not args.half_io: return idx
        return g.op("CAST",[idx],shape,"Cast",InDataType=tf.TensorType.FLOAT16,OutDataType=tf.TensorType.FLOAT32)
    def reshape(idx, shape):
        return g.op("RESHAPE",[idx,g.int_const(shape)],shape,"Reshape")
    def transpose(idx, perm, shape):
        return g.op("TRANSPOSE",[idx,g.int_const(perm)],shape,"Transpose")
    # Boundary remains in the original ONNX layout; convert NCT -> NHWC inside.
    input_idxs, values, shapes = [], {}, {}
    for name in bound:
        shp = list(observed[name].shape)
        idx = g.tensor(name,shp);input_idxs.append(idx);idx = to_float(idx,shp)
        if len(shp)==3:
            _,c,t = shp
            shp = [1,1,t,c]
            idx = reshape(transpose(idx,[0,2,1],[1,t,c]),shp)
        values[name],shapes[name] = idx,shp
    runtime_names = list(bound)
    masks, scales = {}, {}
    if args.scope == "bucket":
        runtime_names.append("bucket_info")
        observed["bucket_info"].astype("<f2" if args.half_io else "<f4").tofile(outdir/("input3.f16" if args.half_io else "input3.f32"))
        info_idx=g.tensor("bucket_info",[1,layout.info]);input_idxs.append(info_idx);info_idx=to_float(info_idx,[1,layout.info])
        def info_slice(begin, length, shape):
            sliced = g.op("SLICE",[info_idx,g.int_const([0,begin]),g.int_const([1,length])],[1,length],"Slice")
            return reshape(sliced,shape)
        for axis,end,offset in ((0,layout.mid,2),(1,layout.high,2+layout.mid)):
            masks[end]=info_slice(offset,end,[1,1,end,1])
            scales[end]=info_slice(axis,1,[1,1,1,1])
    def lookup(k):
        if k not in values:
            a = weights[k]
            if a.ndim==3 and a.shape[0]==1 and a.shape[2]==1:
                a = a.transpose(0,2,1).reshape(1,1,1,-1)
            values[k] = g.const(k,a)
            shapes[k] = list(a.shape)
        return values[k]
    for n in graph.node:
        out = n.output[0]
        if out not in active: continue
        op=n.op_type
        inp = list(n.input)
        opts = {a.name:onnx.helper.get_attribute_value(a) for a in n.attribute}
        x = lookup(inp[0]); shape = list(shapes[inp[0]])
        # Nonzero biases and style can repopulate padded frames: clean *every*
        # neighborhood input, and exclude padding from each AdaIN statistic.
        # The sole length-130 deconv input is LeakyRelu(zero-padded acoustic)
        # and already zero. [1,*,7800] only flows into a left reflection pad.
        original_t=shape[2] if len(shape)==4 else None
        if original_t in masks and op in ("Conv","ConvTranspose","ReduceMean") and inp[0] not in bound:
            x=g.op("MUL",[x,masks[original_t]],shape,"Mul")
        if op=="Conv":
            w = weights[inp[1]].transpose(0,2,1)[:,None,:,:]
            shape[-1] = w.shape[0]
            stride, dilation = opts["strides"][0], opts["dilations"][0]
            assert opts["group"] == 1
            pad_l,pad_r = opts["pads"]
            # Even stride-6 kernel 12 on an odd input uses *explicit* padding:
            # ONNX gives 1300 frames while TFLite SAME would give 1301.
            if stride == 1:
                assert [pad_l,pad_r] == [dilation*(w.shape[2]-1)//2]*2
                padding = tf.Padding.SAME
            else:
                assert dilation==1 and w.shape[2]%stride==0
                # A VALID K=12, stride=6 convolution is identical to a VALID
                # K=2, stride=1 convolution after folding 6 adjacent samples
                # into channels. MT6897 rejects stride=6 for regular Conv2D.
                ntime=shape[2]+pad_l+pad_r
                pad_r -= ntime%stride
                assert pad_r>=0
                pads=np.array([[0,0],[0,0],[pad_l,pad_r],[0,0]],dtype=np.int32)
                pshape=list(shapes[inp[0]]);pshape[2]+=pad_l+pad_r
                x=g.op("PAD",[x,g.const("pads"+str(pads.tolist()),pads,np.int32)],pshape,"Pad")
                x=reshape(x,[1,1,pshape[2]//stride,pshape[3]*stride])
                w=w.reshape(w.shape[0],1,w.shape[2]//stride,w.shape[3]*stride)
                shape[2]=pshape[2]//stride-w.shape[2]+1
                stride=1
                padding = tf.Padding.VALID
            y = g.op("CONV_2D",[x,g.const(inp[1]+".ohwi",w),g.const(inp[2],weights[inp[2]])],shape,"Conv2D",
                Padding=padding,StrideH=1,StrideW=stride,DilationHFactor=1,DilationWFactor=dilation)
        elif op=="Gemm":
            assert opts["transB"]==1 and opts["alpha"]==opts["beta"]==1
            shape=[1,weights[inp[1]].shape[0]]
            y=g.op("FULLY_CONNECTED",[x,g.const(inp[1],weights[inp[1]]),g.const(inp[2],weights[inp[2]])],
                   shape,"FullyConnected")
        elif op=="Unsqueeze":
            assert len(shape)==2 and weights[inp[1]].tolist()==[2]
            shape=[1,1,1,shape[1]];y=reshape(x,shape)
        elif op=="Slice":
            assert weights[inp[3]].tolist()==[1] and shape[:3]==[1,1,1]
            start=int(weights[inp[1]].item());stop=int(weights[inp[2]].item())
            shape[3]=stop-start
            y=g.op("SLICE",[x,g.int_const([0,0,0,start]),g.int_const(shape)],shape,"Slice")
        elif op=="ConvTranspose":
            w=weights[inp[1]].transpose(1,2,0)[:,None,:,:]
            st=opts["strides"][0]
            assert opts["dilations"]==[1] and opts["pads"]==[(w.shape[2]-st)//2]*2
            shape=[1,1,shape[2]*st,w.shape[0]]
            y=g.op("TRANSPOSE_CONV",[g.int_const(shape),g.const(inp[1]+".ohwi",w),x,g.const(inp[2],weights[inp[2]])],
                   shape,"TransposeConv",version=3,Padding=tf.Padding.SAME,StrideH=1,StrideW=st)
        elif op=="Pad":
            assert opts["mode"]==b"reflect" and weights[inp[1]].tolist()==[0,0,1,0,0,0]
            single=[1,1,1,shape[-1]]
            edge=g.op("SLICE",[x,g.int_const([0,0,1,0]),g.int_const(single)],single,"Slice")
            shape[2]+=1
            y=g.op("CONCATENATION",[edge,x],shape,"Concatenation",Axis=2)
        elif op=="ReduceMean":
            assert weights[inp[1]].tolist() == [2]
            shape[2] = 1
            y=g.op("MEAN",[x,g.int_const([2])],shape,"Reducer",KeepDims=True)
            if args.scope=="bucket":
                y=g.op("MUL",[y,scales[original_t]],shape,"Mul")
        elif op in ("Add","Mul","Sub","Div"):
            z = lookup(inp[1])
            shape = list(np.broadcast_shapes(shapes[inp[0]],shapes[inp[1]]))
            y = g.op(op.upper(),[x,z],shape,op)
        elif op=="Pow":
            assert weights[inp[1]].item()==2.0
            y=g.op("MUL",[x,x],shape,"Mul")
        elif op=="Sqrt":
            y=g.op("SQRT",[x],shape)
        elif op=="Sin" and args.sin=="native":
            y=g.op("SIN",[x],shape)
        elif op=="Sin" and args.sin=="fold":
            # These residual-block Sin outputs flow only to square. Fold |x| through mirrored
            # half-periods, then approximate sin on [0,pi/2].
            def c(v): return g.const(str(v), np.float32(v))
            def bin_(op,v,w): return g.op(op.upper(),[v,w],shape,op)
            assert all(m.op_type=="Pow" and weights[m.input[1]].item()==2
                       for m in graph.node if out in m.input)
            z = g.op("ABS",[x],shape)
            folds = (8,4,2,1,.5)
            # This layer has measured |x|=64.69 on the default utterance.
            if args.scope=="bucket" and n.name==PREFIX+"resblocks.1/Sin_5":
                folds = (16,*folds)
            z = g.op("MINIMUM",[z,c(2*folds[0]*np.pi)],shape)
            for k in folds:
                z = g.op("MINIMUM",[z,bin_("Sub",c(2*k*np.pi),z)],shape)
            z = bin_("Mul",z,c(1/np.pi))
            q = bin_("Mul",bin_("Mul",c(4),z),bin_("Sub",c(1),z))
            y = bin_("Mul",q,bin_("Add",c(.775),bin_("Mul",c(.225),q)))
        elif op=="Sin":
            # Reduce to [-pi,pi), parabola + correction (max error ~0.0011).
            def unary(op,v): return g.op(op,[v],shape)
            def binop(op,v,w): return g.op(op.upper(),[v,w],shape,op)
            def scalar(x): return g.const(str(x),np.float32(x))
            p = binop("Mul",x,scalar(1/(2*np.pi)))
            p = binop("Sub",p,unary("FLOOR",binop("Add",p,scalar(.5))))
            z = binop("Mul",p,scalar(2))
            q = binop("Mul",binop("Mul",z,scalar(4)),binop("Sub",scalar(1),unary("ABS",z)))
            y = binop("Mul",q,binop("Add",scalar(.775),binop("Mul",scalar(.225),unary("ABS",q))))
        elif op=="LeakyRelu":
            y=g.op("LEAKY_RELU",[x],shape,"LeakyRelu",Alpha=opts["alpha"])
        else: raise NotImplementedError((op,n.name))
        values[out]=y
        shapes[out]=shape
    c = observed[OUTPUT].shape[1]
    o = reshape(values[OUTPUT],[1,time,c])
    y = transpose(o,[0,2,1],out_shape)
    if args.half_io:
        y=g.op("CAST",[y],out_shape,"Cast",name="physical_output_fp16",InDataType=tf.TensorType.FLOAT32,OutDataType=tf.TensorType.FLOAT16)
    spec = g.finish(input_idxs,y)
    (outdir/"late.tflite").write_bytes(spec)
    lite=Interpreter(model_content=spec,num_threads=4)
    lite.allocate_tensors()
    for detail,name in zip(lite.get_input_details(),runtime_names,strict=True):
        assert detail["name"] == name
        lite.set_tensor(detail["index"],observed[name].astype(detail["dtype"],copy=False))
    lite.invoke()
    y=lite.get_tensor(lite.get_output_details()[0]["index"]);ref=observed[OUTPUT]
    delta = y[:,:,:ref.shape[2]]-ref
    stats={"sin":args.sin,"scope":args.scope,"inputs":bound,"input_shapes":[list(observed[k].shape) for k in bound],
           "output":OUTPUT,"shape_out":list(y.shape), "ort_version":ort.__version__,
           "onnx_nodes":len(active),"folded_style_terms":len(style_terms),"style_guard":"exact baseline/fixture/style.npy" if args.scope=="late" else None,
           "rmse":float(np.sqrt(np.mean(delta**2))),"peak_error":float(np.abs(delta).max()),
           "relative_l2":float(np.linalg.norm(delta)/np.linalg.norm(ref))}
    if args.half_io: stats.update(runtime_dtype="float16")
    if args.scope=="bucket":
        stats.update(runtime_inputs=runtime_names,runtime_input_shapes=[list(observed[k].shape) for k in runtime_names],
                     capacity=layout.capacity,fixture_dir=str(args.fixture),fixture_input_shapes=[list(valid_refs[k].shape) for k in bound],
                     fixture_output_shape=list(ref.shape),info_offsets={"mean_scales":[0,2],"mask_20d":[2,2+layout.mid],"mask_120d_plus_1":[2+layout.mid,layout.info]})
    if args.scope=="late": stats.update(input=bound[0],shape_in=stats["input_shapes"][0])
    print(stats,flush=True)
    (outdir/"reference.json").write_text(json.dumps(stats,indent=2)+"\n")
    (outdir/"onnx_nodes.json").write_text(json.dumps([n.name for n in graph.node if n.output[0] in active],indent=2)+"\n")

if __name__=="__main__": main()


