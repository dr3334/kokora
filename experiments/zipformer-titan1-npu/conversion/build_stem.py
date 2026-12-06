from pathlib import Path
import collections, json, sys
import numpy as np
import onnx, onnxruntime as ort, tflite as t
from onnx import helper, numpy_helper
from ai_edge_litert.interpreter import Interpreter

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT/'encoder'))
from tflite_graph import Graph

MODEL = ROOT/'models/zipformer-small-bilingual-zh-en-2023-02-16/encoder-epoch-99-avg-1.onnx'
DOMAIN = 'kokora'
OUTPUT = '/encoder_embed/out/Add_output_0'
MACS = 213120 + 1617408 + 11206656 + 9961472

def references(model, outputs, end_names):
    node_pos = {n.name: i for i,n in enumerate(model.graph.node)}
    loc = {v: n for n in model.graph.node for v in n.output}
    visited = set(end_names)
    names = set()
    def visit(key):
        if key in visited:
            return
        visited.add(key)
        if key in loc:
            n = loc[key]
            if n.name in names:
                return
            names.add(n.name)
            for source in n.input:
                if source:
                    visit(source)
    for o in outputs:
        visit(o)
    return sorted(names, key=node_pos.__getitem__)

def replace(model, outputs, inputs, shapes, archive, npu_names):
    node_seq = list(model.graph.node)
    mapping = {v: n for n in node_seq for v in n.output}
    names = set(npu_names)
    needed_others = {v for n in node_seq if n.name not in names for v in n.input} | {v.name for v in model.graph.output}
    overlaps = {v for n in node_seq if n.name in names for v in n.output} & (needed_others - set(outputs))
    if overlaps:
        raise ValueError(f'Partition has undeclared outputs: {sorted(overlaps)}')
    custom = helper.make_node('NeuronPartition', inputs, outputs, name=f'MDLA/{archive}', domain=DOMAIN,
                              archive=archive, output_shapes=';'.join(','.join(map(str,s)) for s in shapes))
    at = max(i for i,n in enumerate(node_seq) if n.name in names)
    del model.graph.node[:]
    model.graph.node.extend([custom if i == at else n for i,n in enumerate(node_seq)
                             if i == at or n.name not in names])
    # Existing original ordering (which includes the replacement after all its inputs)
    # is authoritative. Remove only now-unused graph parameters.
    used = {v for n in model.graph.node for v in n.input} | {v.name for v in model.graph.output}
    keep = [v for v in model.graph.initializer if v.name in used]
    del model.graph.initializer[:]
    model.graph.initializer.extend(keep)
    infor = {v.name for v in model.graph.value_info} | {v.name for v in model.graph.output}
    for o,s in zip(outputs,shapes):
        if o not in infor:
            model.graph.value_info.append(helper.make_tensor_value_info(o, onnx.TensorProto.FLOAT, s))
    model.opset_import.append(helper.make_opsetid(DOMAIN, 1))
    onnx.checker.check_model(model)

def build_tflite(m):
    weights = {x.name: numpy_helper.to_array(x) for x in m.graph.initializer}
    nodes = {x.name: x for x in m.graph.node}
    graph = Graph()
    inp = graph.tensor('x', [1,39,80])
    def reshape(v, shape):
        return graph.op('RESHAPE', [v, graph.int_const(shape)], shape, 'Reshape')
    def binary(op, a, b, shape):
        return graph.op(op, [a,b], shape, op.title())
    x = reshape(inp,[1,39,80,1])
    shape = [1,39,82,1]
    pads = graph.const('first-conv-pads',[[0,0],[0,0],[1,1],[0,0]],np.int32)
    x = graph.op('PAD',[x,pads],shape,'Pad')
    for conv,activation,shape,strides in [(0,2,[1,37,80,8],(1,1)), (3,5,[1,18,39,32],(2,2)), (6,8,[1,16,19,128],(1,2))]:
        n = nodes[f'/encoder_embed/conv/conv.{conv}/Conv']
        w,b = n.input[1:]
        x = graph.op('CONV_2D',[x, graph.const(w,weights[w].transpose(0,2,3,1)), graph.const(b,weights[b])],
                     shape, 'Conv2D', Padding=t.Padding.VALID, StrideH=strides[0], StrideW=strides[1],
                     DilationHFactor=1, DilationWFactor=1)
        cname = f'/encoder_embed/conv/conv.{activation}/Constant'
        shift = numpy_helper.to_array(nodes[cname].attribute[0].t)
        shifted = binary('SUB',x,graph.const(cname,shift),shape)
        x = binary('MUL',x,graph.op('LOGISTIC',[shifted],shape),shape)
    x = reshape(x,[1,16,2432])
    out_w = weights[nodes['/encoder_embed/out/MatMul'].input[1]]
    # The NHWC feature flatten is frequency-major; ONNX used channel-major.
    w = out_w.reshape(128,19,256).transpose(1,0,2).reshape(2432,256).T
    b = weights['encoder.encoder_embed.out.bias']
    x = graph.op('FULLY_CONNECTED',[x,graph.const('embed.out.weight',w),graph.const('embed.out.bias',b)],
                 [1,16,256],'FullyConnected',version=5,KeepNumDims=True,name=OUTPUT)
    return graph.finish(inp,x)

def main():
    out = HERE/'stem'
    out.mkdir(exist_ok=True)
    model = onnx.load(MODEL)
    names = references(model,[OUTPUT],['x'])
    p = out/'stem.tflite'
    p.write_bytes(build_tflite(model))
    onx_bytes = model.SerializeToString()
    weights = {x.name: x for x in model.graph.initializer}
    nodes = [n for n in model.graph.node if n.name in set(names)]
    constants = {v for n in nodes for v in n.input} & set(weights)
    ref = helper.make_model(helper.make_graph(nodes, 'stem_ref',
                           [helper.make_tensor_value_info('x',onnx.TensorProto.FLOAT,[1,39,80])],
                           [helper.make_tensor_value_info(OUTPUT,onnx.TensorProto.FLOAT,[1,16,256])],
                           initializer=[weights[x] for x in sorted(constants)]), opset_imports=list(model.opset_import),
                           ir_version=model.ir_version)
    onnx.save(ref,out/'reference.onnx')
    opts = ort.SessionOptions(); opts.intra_op_num_threads = 1
    sess = ort.InferenceSession(ref.SerializeToString(),opts,providers=['CPUExecutionProvider'])
    litert = Interpreter(model_path=str(p),num_threads=1)
    litert.allocate_tensors()
    i, o = litert.get_input_details()[0]['index'], litert.get_output_details()[0]['index']
    stats = []
    rng = np.random.default_rng(431)
    for label, x in {'zeros': np.zeros([1,39,80],np.float32),
                     'random': rng.normal(0,5,[1,39,80]).astype(np.float32),
                     'log_fbank_like': rng.normal(-8,6,[1,39,80]).astype(np.float32)}.items():
        truth = sess.run(None,{'x':x})[0]
        litert.set_tensor(i,x); litert.invoke(); result=litert.get_tensor(o)
        abs_error=float(np.max(np.abs(truth-result)))
        rel=float(np.linalg.norm(truth-result)/max(np.linalg.norm(truth),1.e-10))
        np.testing.assert_allclose(result,truth,rtol=1.0e-4,atol=3.0e-5)
        stats.append(dict(case=label,peak_abs_error=abs_error,rel_l2=rel))
        if label == 'log_fbank_like':
            x.tofile(out/'input0.f32'); truth.tofile(out/'expected0.f32')
    original = onnx.load_model_from_string(onx_bytes)
    prop = lambda xs: [x.SerializeToString() for x in xs]
    replace(model,[OUTPUT],['x'],[[1,16,256]],'zipformer-stem.dla',names)
    assert all(prop(getattr(original.graph,n)) == prop(getattr(model.graph,n)) for n in ('input','output'))
    assert prop(model.metadata_props)==prop(original.metadata_props)
    onnx.save(model,out/'encoder-neuron.onnx')
    npu_set=set(names)
    acc=lambda arr: dict(collections.Counter(n.op_type for n in arr))
    (out/'partition.json').write_text(json.dumps({
        'archive':'zipformer-stem.dla','onnx_inputs':{'x':[1,39,80]},'onnx_outputs':{OUTPUT:[1,16,256]},
        'boundary_bytes_float32':(39*80+16*256)*4,'npu_original_nodes':names,
        'npu_original_op_counts':acc(nodes),'cpu_original_op_counts':acc(n for n in original.graph.node if n.name not in npu_set),
        'macs_per_chunk':MACS,'mac_share_parent_encoder':MACS/168479936,'host_litert_vs_fp32_onnx':stats
    },indent=2)+'\n',encoding='utf8')
    print(stats)

if __name__ == '__main__':
    main()
