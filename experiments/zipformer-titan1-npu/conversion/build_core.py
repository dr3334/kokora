"""Map static batch=1 Zipformer FP32 math to TFLite while keeping INT64 state in ORT."""
import argparse
import collections
import json
from pathlib import Path
import numpy as np
import onnx, onnxruntime as ort, tflite as t
from onnx import helper, TensorProto
from ai_edge_litert.interpreter import Interpreter
from build_stem import Graph, MODEL, DOMAIN
from static_inspect import specialize, shapes_and_dtypes, DTYPES

HERE=Path(__file__).resolve().parent

class TypedGraph(Graph):
    def __init__(self):
        super().__init__()
        self.next_type=t.TensorType.FLOAT32

    def tensor(self,name,shape,data=None):
        if self.next_type==t.TensorType.FLOAT32 or data is not None:
            return super().tensor(name,shape,data)
        self.tensors.append(self.table('Tensor',Shape=self.ints(shape),Type=self.next_type,
                                       Buffer=0,Name=self.b.CreateString(name),HasRank=True))
        self.next_type=t.TensorType.FLOAT32
        return len(self.tensors)-1

    def input16(self,name,shape):
        self.next_type=t.TensorType.FLOAT16
        return self.tensor(name,shape)

    def cast(self,x,shape,src,dst):
        self.next_type=dst
        return self.op('CAST',[x],shape,'Cast',InDataType=src,OutDataType=dst)

class Lower:
    def __init__(self,w,s,*,positions='slice',depthwise='native',in_ports=(),half_io=False):
        self.w=w
        self.s=s
        self.g=TypedGraph()
        self.ts={}
        self.positions=positions
        self.depthwise=depthwise
        self.ports=tuple(in_ports)
        self.in_ports=[]
        self.half_io=half_io
        for n in self.ports:
            if half_io:
                p=self.g.input16(n,self.shape(n))
                self.in_ports.append(p)
                # All model inputs must be declared before emitting their casts.
            else:
                self.in_ports.append(self.g.tensor(n,self.shape(n)))
        for n,p in zip(self.ports,self.in_ports):
            self.ts[n]=self.g.cast(p,self.shape(n),t.TensorType.FLOAT16,t.TensorType.FLOAT32) if half_io else p
        self.count=collections.Counter()

    def shape(self,n):
        return list(self.s[n][1])

    def finish(self,outs):
        tensors=[self.g.cast(self.ts[v],self.shape(v),t.TensorType.FLOAT32,t.TensorType.FLOAT16)
                 if self.half_io else self.ts[v] for v in outs]
        return self.g.finish(self.in_ports,tensors)

    def val(self,n):
        if n not in self.ts:
            self.ts[n]=self.g.const(n,self.w[n])
        return self.ts[n]

    def reshape(self,x,shape,*,old=None):
        if old==shape: return x
        return self.g.op('RESHAPE',[x,self.g.int_const(shape)],shape,'Reshape')

    def transpose(self,x,shape,perm):
        ds=[shape[i] for i in perm]
        if [i for i in perm if shape[i]!=1]==[i for i,d in enumerate(shape) if d!=1]:
            return self.reshape(x,ds,old=shape)
        return self.g.op('TRANSPOSE',[x,self.g.int_const(perm)],ds,'Transpose')

    def binary(self,op,x,y,shape):
        return self.g.op(op,[x,y],shape,op[0]+op[1:].lower())

    def concat(self,vs,shape,axis):
        return self.g.op('CONCATENATION',vs,shape,'Concatenation',Axis=axis)

    def slice(self,x,starts,shape):
        return self.g.op('SLICE',[x,self.g.int_const(starts),self.g.int_const(shape)],shape,'Slice')

    def fc(self,x,w,b,shape,name):
        return self.g.op('FULLY_CONNECTED',[x,self.g.const(name+'W',w),self.g.const(name+'B',b)],
                        shape,'FullyConnected',version=5,KeepNumDims=True)
    def pad(self,x,src,padding,name):
        if not any(any(x) for x in padding): return x
        shape=[i+sum(p) for i,p in zip(src,padding)]
        return self.g.op('PAD',[x,self.g.const(name+'pad',padding,np.int32)],shape,'Pad')

    def conv(self,x,src,ds,w,b,a,name):
        rank=len(src)
        if rank==3:
            x=self.transpose(x,src,[0,2,1])
            old=[src[0],1,src[2],src[1]]
            x=self.reshape(x,old)
            nhwc=[ds[0],1,ds[2],ds[1]]
            stride=[1,*a['strides']]
            dil=[1,*a['dilations']]
            pl,pr=a['pads']
            padding=[[0,0],[0,0],[pl,pr],[0,0]]
            w=w[:,:,None,:]
        else:
            x=self.transpose(x,src,[0,2,3,1])
            old=[src[0],src[2],src[3],src[1]]
            nhwc=[ds[0],ds[2],ds[3],ds[1]]
            stride=a['strides']
            dil=a['dilations']
            pt,pl,pb,pr=a['pads']
            padding=[[0,0],[pt,pb],[pl,pr],[0,0]]
        x=self.pad(x,old,padding,name)
        opts=dict(Padding=t.Padding.VALID,StrideH=stride[0],StrideW=stride[1],
                  DilationHFactor=dil[0],DilationWFactor=dil[1])
        g=a['group']
        if g==1:
            w=w.transpose(0,2,3,1)
            x=self.g.op('CONV_2D',[x,self.g.const(name+'W',w),self.g.const(name+'B',b)],
                        nhwc,'Conv2D',**opts)
        else:
            assert g==w.shape[0]==src[1] and w.shape[1]==1 and rank==3
            if self.depthwise=='native':
                w=w.transpose(1,2,3,0)
                x=self.g.op('DEPTHWISE_CONV_2D',[x,self.g.const(name+'W',w),self.g.const(name+'B',b)],
                            nhwc,'DepthwiseConv2D',DepthMultiplier=1,**opts)
            else:
                # Split a wide 31-tap depthwise filter into exactly four groups.
                assert nhwc[1]==1 and w.shape[2]==1 and b.size==g and opts['StrideW']==1 and opts['DilationWFactor']==1
                accum=None; full_w=nhwc[2]+w.shape[3]-1
                for offset in range(0,w.shape[3],8):
                    tap=w[:,:, :,offset:offset+8].transpose(1,2,3,0)
                    n=tap.shape[2]
                    section=self.slice(x,[0,0,offset,0],[nhwc[0],1,nhwc[2]+n-1,g])
                    bc=b if accum is None else np.zeros_like(b)
                    result=self.g.op('DEPTHWISE_CONV_2D',[section,self.g.const(f'{name}{offset}W',tap),self.g.const(f'{name}{offset}B',bc)],nhwc,
                                     'DepthwiseConv2D',DepthMultiplier=1,**opts)
                    accum=result if accum is None else self.binary('ADD',accum,result,nhwc)
                x=accum
        if rank==3:
            return self.transpose(self.reshape(x, [ds[0],ds[2],ds[1]]), [ds[0],ds[2],ds[1]],[0,2,1])
        return self.transpose(x,nhwc,[0,3,1,2])

    def lower(self,n):
        op=n.op_type
        ip=list(n.input); y=list(n.output); shape=self.shape(y[0]); a={a.name:helper.get_attribute_value(a) for a in n.attribute}
        v=self.val
        if op in ('Add','Sub','Mul'):
            z=self.binary(op.upper(),v(ip[0]),v(ip[1]),shape)
        elif op=='Sigmoid':
            z=self.g.op('LOGISTIC',[v(ip[0])],shape)
        elif op=='Softmax':
            axis=a['axis']%len(shape)
            if axis==len(shape)-1:
                z=self.g.op('SOFTMAX',[v(ip[0])],shape,'Softmax',Beta=1.)
            else:
                perm=[i for i in range(len(shape)) if i!=axis]+[axis]
                dim=[shape[i] for i in perm]
                x=self.transpose(v(ip[0]),shape,perm)
                z=self.transpose(self.g.op('SOFTMAX',[x],dim,'Softmax',Beta=1.),
                                 dim,[perm.index(i) for i in range(len(shape))])
        elif op in ('ReduceMean','ReduceSum'):
            if op=='ReduceMean':
                axes=a['axes']
            else:
                axes=self.w[ip[1]].tolist()
            src=self.shape(ip[0])
            axes=[i%len(src) for i in axes]
            z=self.g.op('MEAN' if op=='ReduceMean' else 'SUM',[v(ip[0]),self.g.int_const(axes)],
                        shape,'Reducer',KeepDims=bool(a.get('keepdims',1)))
        elif op=='Pow':
            assert self.w[ip[1]]==-0.5
            z=self.g.op('RSQRT',[v(ip[0])],shape)
        elif op=='Concat':
            z=self.concat([v(i) for i in ip],shape,a['axis']%len(shape))
        elif op in ('Reshape','Unsqueeze'):
            z=self.reshape(v(ip[0]),shape,old=self.shape(ip[0]))
        elif op=='Transpose':
            z=self.transpose(v(ip[0]),self.shape(ip[0]),a['perm'])
        elif op=='Slice':
            src=self.shape(ip[0]); orig=list(src)
            starts=[0]*len(src); sizes=list(src); steps=self.w[ip[4]].tolist()
            if any(s!=1 for s in steps):
                ends=list(src); strides=[1]*len(src)
                for st,en,ax,step in zip(self.w[ip[1]],self.w[ip[2]],self.w[ip[3]],steps):
                    ax=int(ax)%len(src)
                    st,en,step=slice(int(st),int(en),int(step)).indices(src[ax])
                    starts[ax],ends[ax],strides[ax]=st,en,step
                z=self.g.op('STRIDED_SLICE',[v(ip[0]),self.g.int_const(starts),self.g.int_const(ends),self.g.int_const(strides)],
                            shape,'StridedSlice')
            else:
                for st,en,ax in zip(self.w[ip[1]],self.w[ip[2]],self.w[ip[3]]):
                    ax=int(ax)%len(src)
                    first,last,_=slice(int(st),int(en)).indices(src[ax])
                    starts[ax],sizes[ax]=first,last-first
                assert sizes==shape,(n,src,starts,sizes,shape)
                z=self.slice(v(ip[0]),starts,shape) if starts!=[0]*len(src) or shape!=src else v(ip[0])
        elif op=='Gather':
            src=self.shape(ip[0]); axis=a.get('axis',0)%len(src)
            assert self.w[ip[1]].ndim==0
            starts=[0]*len(src);starts[axis]=int(self.w[ip[1]])%src[axis]
            ds=list(src);ds[axis]=1
            z=self.reshape(self.slice(v(ip[0]),starts,ds),shape,old=ds)
        elif op=='Split':
            src=self.shape(ip[0]); axis=a['axis']%len(src); off=0
            for o in y:
                ds=self.shape(o); starts=[0]*len(src);starts[axis]=off
                self.ts[o]=self.slice(v(ip[0]),starts,ds)
                off+=ds[axis]
            assert off==src[axis]
            return
        elif op=='GatherElements':
            assert self.positions=='slice' and a['axis']==1
            src=self.shape(ip[0]); q,keys=src; wanted=shape[1]; steps=keys-wanted+1; heads=q//steps
            assert q%steps==0 and np.array_equal(
                self.w[ip[1]],np.arange(wanted)[None]+np.tile(np.arange(steps-1,-1,-1),heads)[:,None])
            x=self.reshape(v(ip[0]),[heads,steps*keys])
            x=self.slice(x,[0,steps-1],[heads,steps*(keys-1)])
            x=self.reshape(x,[heads,steps,keys-1])
            z=self.reshape(self.slice(x,[0,0,0],[heads,steps,wanted]),shape)
        elif op=='Expand':
            # MDLA cannot broadcast complementary dimensions for this 4-D
            # upsample. The only expanded axis is a singleton; concatenate
            # the same slice repeatedly rather than introduce a float op.
            src=self.shape(ip[0])
            axes=[j for j,(i,o) in enumerate(zip(src,shape)) if i!=o]
            assert len(axes)==1 and src[axes[0]]==1
            axis=axes[0]
            z=self.concat([v(ip[0])]*shape[axis],shape,axis)
        elif op=='CumSum':
            # Lower dynamic values at a fixed axis 0 via a prefix-sum matrix.
            src=self.shape(ip[0]); ts=src[0]
            assert int(self.w[ip[1]])==0 and not a['exclusive'] and not a['reverse']
            p=list(range(1,len(src)))+[0]; ss=[src[i] for i in p]
            x=self.transpose(v(ip[0]),src,p)
            z=self.fc(x,np.tri(ts,dtype=np.float32),np.zeros(ts,np.float32),ss,n.name)
            z=self.transpose(z,ss,[len(src)-1]+list(range(len(src)-1)))
        elif op=='Conv':
            z=self.conv(v(ip[0]),self.shape(ip[0]),shape,self.w[ip[1]],self.w[ip[2]],a,n.name)
        elif op in ('MatMul','Gemm'):
            if ip[1] in self.w and self.w[ip[1]].ndim==2:
                w=self.w[ip[1]]
                assert w.ndim==2
                if op=='Gemm':
                    assert not a['transA'] and a['alpha']==a['beta']==1
                    if not a['transB']:w=w.T
                    b=self.w[ip[2]]
                else:
                    w=w.T;b=np.zeros(w.shape[0],np.float32)
                z=self.fc(v(ip[0]),w,b,shape,n.name)
            else:
                assert op=='MatMul'
                z=self.g.op('BATCH_MATMUL',[v(ip[0]),v(ip[1])],shape,'BatchMatMul')
        else:
            raise ValueError(f'unsupported {n.name} {op}')
        self.ts[y[0]]=z

def reassemble(m, original, selected, ins, outs, s, archive, half_io=False):
    kept=[n for n in m.graph.node if n.name not in selected]
    produced={v for n in kept for v in n.output}
    outside={x.name for x in m.graph.input}|{x.name for x in m.graph.initializer}
    since={v for v in ins if v in produced or v in outside}
    assert len(since)==len(ins)
    in_half = [f'mdla_in_f16_{i}' for i,_ in enumerate(ins)]
    out_half = [f'mdla_out_f16_{i}' for i,_ in enumerate(outs)]
    helper_node=helper.make_node('NeuronPartitionFp16' if half_io else 'NeuronPartition',
                                in_half if half_io else ins,out_half if half_io else outs,
                                name='MDLA/'+archive,domain=DOMAIN,archive=archive,
                                output_shapes=';'.join(','.join(map(str,s[v][1])) for v in outs))
    # CPU-only accounting for length caches is independent of all floated model outputs.
    available=set(outside)
    adapters = ([helper.make_node('Cast',[v],[p],name=p,to=TensorProto.FLOAT16) for v,p in zip(ins,in_half)]+
                [helper.make_node('Cast',[p],[v],name=p,to=TensorProto.FLOAT) for p,v in zip(out_half,outs)]
                if half_io else [])
    pending=kept+adapters+[helper_node]
    nodes=[]
    while pending:
        nxt=[]
        for n in pending:
            if all(not i or i in available for i in n.input):
                nodes.append(n); available.update(n.output)
            else:
                nxt.append(n)
        if len(nxt)==len(pending):raise ValueError('CPU↔NPU cycle: missing '+str(sorted({i for n in nxt for i in n.input if i and i not in available})))
        pending=nxt
    used={v for n in nodes for v in n.input}
    cpu=helper.make_model(helper.make_graph(nodes,'zipformer_static_hybrid',list(original.graph.input),list(original.graph.output),
                    initializer=[x for x in m.graph.initializer if x.name in used]),
                    opset_imports=list(original.opset_import)+[helper.make_opsetid(DOMAIN,1)],ir_version=original.ir_version)
    cpu.metadata_props.extend(original.metadata_props)
    for v in outs:
        if not any(x.name==v for x in cpu.graph.output):
            cpu.graph.value_info.append(helper.make_tensor_value_info(v,TensorProto.FLOAT,s[v][1]))
    if half_io:
        for original_name,new_name in zip(ins+outs,in_half+out_half):
            cpu.graph.value_info.append(helper.make_tensor_value_info(new_name,TensorProto.FLOAT16,s[original_name][1]))
    onnx.checker.check_model(cpu)
    as_bytes=lambda pts: [p.SerializeToString() for p in pts]
    assert as_bytes(cpu.graph.input)==as_bytes(original.graph.input)
    assert as_bytes(cpu.graph.output)==as_bytes(original.graph.output)
    assert as_bytes(cpu.metadata_props)==as_bytes(original.metadata_props)
    return cpu

def scan(m,s,w):
    # Preserve exact INT64 processed frame counters and compute their dynamic
    # scalar cast+inverse in FP32 CPU, not relaxed FP16. The rest is float.
    outputs={v.name for v in m.graph.output}
    selected={n.name for n in m.graph.node
              if n.op_type not in ('Cast','Reciprocal') and all(s[v][0]=='float' for v in n.output)}
    nodes=[n for n in m.graph.node if n.name in selected]
    producers={v for n in nodes for v in n.output}
    hosts={v for n in m.graph.node if n.name not in selected for v in n.input}|outputs
    out=[v for n in nodes for v in n.output if v in hosts]
    inp=list(dict.fromkeys(v for n in nodes for v in n.input if v and v not in w and v not in producers))
    assert all(s[v][0]=='float' for v in inp+out)
    return selected, nodes, inp,out

def check_litert(out, m, emitted, ins, outs, w, s):
    # Collect actual CPU boundary values from a valid sequence. These random
    # log-Fbank-like features are deterministic model execution fixtures.
    opt=ort.SessionOptions();opt.intra_op_num_threads=1;opt.graph_optimization_level=ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
    opt.log_severity_level=3
    traced=onnx.load_model_from_string(m.SerializeToString())
    orig_names={v.name for v in traced.graph.output}
    extra=[i for i in ins if i not in orig_names and not any(v.name==i for v in traced.graph.input)]
    for x in extra:traced.graph.output.append(helper.make_tensor_value_info(x,TensorProto.FLOAT,s[x][1]))
    run=ort.InferenceSession(traced.SerializeToString(),opt,providers=['CPUExecutionProvider'])
    ref={v.name:np.zeros(s[v.name][1],dtype=DTYPES[v.type]) for v in run.get_inputs()}
    rec=Interpreter(model_content=emitted,num_threads=1)
    rec.allocate_tensors()
    wanted_out=[v.name for v in run.get_outputs()]
    sizes=rec.get_input_details()
    get_out=rec.get_output_details()
    assert len(sizes)==len(ins) and len(get_out)==len(outs)
    rng=np.random.default_rng(1337)
    compare={}
    for block,kind in enumerate(('zero','random0','random1','random2')):
        if block:
            ref['x']=rng.normal(-7.,5.,size=ref['x'].shape).astype(np.float32)
        asked=list(dict.fromkeys(wanted_out+outs))
        # outs here are the public outputs; length counter updates remain native.
        truth=dict(zip(asked,run.run(asked,ref)))
        for d,v in zip(sizes,ins):
            rec.set_tensor(d['index'],(ref[v] if v in ref else truth[v]).astype(d['dtype'],copy=False))
        rec.invoke()
        compare[kind]={}
        for d,v in zip(get_out,outs):
            predicted=rec.get_tensor(d['index']).astype(np.float32,copy=False)
            real=truth[v]
            delta=predicted-real
            abs_err=float(np.max(np.abs(delta)))
            rel=float(np.linalg.norm(delta)/max(np.linalg.norm(real),1.))
            compare[kind][v]=[abs_err,rel]
            if block==2:
                predicted.tofile(out/f'cpu-tflite-out{len(compare[kind])-1}.f32')
                real.tofile(out/f'expected{len(compare[kind])-1}.f32')
        if block==2:
            for i,v in enumerate(ins): (ref[v] if v in ref else truth[v]).tofile(out/f'input{i}.f32')
        for v in run.get_inputs():
            if v.name.startswith('cached_'): ref[v.name]=truth['new_'+v.name]
    (out/'litert-vs-ort.json').write_text(json.dumps(compare,indent=2)+'\n')
    print('max abs, rel L2 CPU LiteRT vs ONNX',max(d[0] for c in compare.values() for d in c.values()),
          max(d[1] for c in compare.values() for d in c.values()))

def main():
    p=argparse.ArgumentParser()
    p.add_argument('name',default='float-core',nargs='?')
    p.add_argument('--split-depthwise',action='store_true')
    p.add_argument('--no-check',action='store_true')
    p.add_argument('--half-io',action='store_true')
    a=p.parse_args()
    path=HERE/'static.onnx'; m=specialize(path)
    original=onnx.load(MODEL); w,s=shapes_and_dtypes(path,m)
    sel,nodes,ins,outs=scan(m,s,w)
    out=HERE/a.name;out.mkdir(exist_ok=True)
    archive=a.name+'.dla'
    print(f'{len(sel)} FLOAT ONNX nodes, {len(ins)} inputs and {len(outs)} outputs',flush=True)
    lower=Lower(w,s,depthwise='split' if a.split_depthwise else 'native',in_ports=ins,half_io=a.half_io)
    for n in nodes:
        try:lower.lower(n)
        except Exception:
            print(n.name,n.op_type,[(i,s[i]) for i in n.input])
            raise
    tf=lower.finish(outs)
    (out/(a.name+'.tflite')).write_bytes(tf)
    onnx.save(reassemble(m,original,sel,ins,outs,s,archive,half_io=a.half_io),out/'encoder-neuron.onnx')
    attrs=lambda n: dict(name=n.name,op=n.op_type,inputs={i:s[i] for i in n.input},outputs={i:s[i] for i in n.output})
    original_by_output={o:n for n in original.graph.node for o in n.output}
    checked=set()
    def check_upstream(v):
        n=original_by_output.get(v)
        if not n or n.name in checked or v in ins: return
        checked.add(n.name)
        for i in n.input:check_upstream(i)
    for v in outs:check_upstream(v)
    cpu=[attrs(n) for n in m.graph.node if n.name not in sel]
    element_bytes=2 if a.half_io else 4
    lowered_counts=collections.Counter(n.op_type for n in nodes)
    # ORT folds ten constant positional projections, and rewrites 92 of the
    # remaining MatMuls into Gemm (static reshapes and matrix+bias fusion).
    tracked={n.name.removesuffix('/MatMulAddFusion') for n in nodes if n.op_type in ('MatMul','Gemm')}
    folded=[n.name for n in original.graph.node if n.op_type=='MatMul' and n.name not in tracked]
    assert len(folded)==10 and all(v.startswith('/linear_pos') for v in folded)
    assert (lowered_counts['Conv'],lowered_counts['MatMul'],lowered_counts['Gemm'])==(63,60,92)
    lowered_core_macs=sum(int(np.prod(s[n.output[0]][1]))*(int(np.prod(w[n.input[1]].shape[1:])) if n.op_type=='Conv'
                     else int(s[n.input[0]][1][-1])) for n in nodes if n.op_type in ('Conv','MatMul','Gemm'))
    assert lowered_core_macs==166653120
    (out/'partition.json').write_text(json.dumps(dict(archive=archive,inputs={x:s[x] for x in ins},outputs={x:s[x] for x in outs},
       physical_dtype='float16' if a.half_io else 'float32',
       logical_boundary_bytes=element_bytes*sum(int(np.prod(s[x][1])) for x in ins+outs),
       original_node_count=len(original.graph.node),
       static_node_count=len(m.graph.node),
       original_core_macs_per_chunk=168479936,
       lowered_core_macs_per_chunk=lowered_core_macs,
       folded_constant_position_macs_per_chunk=168479936-lowered_core_macs,
       folded_constant_position_matmuls=folded,
       source_original_nodes_dependency_superset=sorted(checked),
       lowered_node_counts=lowered_counts,lowered=[attrs(n) for n in nodes],cpu=cpu,
       boundary_cpu_casts=({'cast_to_float16':len(ins),'cast_to_float32':len(outs)} if a.half_io else {})),indent=2)+'\n')
    if not a.no_check:check_litert(out,m,tf,ins,outs,w,s)

if __name__=='__main__':main()
