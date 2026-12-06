"""Replace an ONNX tensor producer by a Neuron run; retain everything else reachable."""
import argparse
from pathlib import Path
import onnx
from onnx import helper, TensorProto

DOMAIN = "org.kokora.neuron"
ENC_IN = "/encoder/bert/embeddings/LayerNorm/LayerNormalization_output_0"
ENC_OUT = "/encoder/bert_encoder/Add_output_0"

def replace_region(model, inputs, output, out_shape, dla_file, in_shapes):
    graph = model.graph
    if any(node.attribute and any(a.type in (a.GRAPH, a.GRAPHS) for a in node.attribute)
           for node in graph.node):
        raise ValueError("Nested scopes require a capture-aware pruner")
    producers = {s: n for n in graph.node for s in n.output if s}
    if output not in producers or not inputs or len(inputs) != len(in_shapes):
        raise ValueError("Invalid partition interface")
    # A separate numeric suffix for multi-input kernels gives ORT an exact schema.
    op = "NeuronRun" if len(inputs) == 1 else f"NeuronRun{len(inputs)}"
    custom = helper.make_node(op, inputs, [output], name="NPU/" + dla_file,
                              domain=DOMAIN, archive=dla_file, out_shape=out_shape,
                              **{f"in_shape_{i}": shape for i, shape in enumerate(in_shapes)})
    old = producers[output]
    producers[output] = custom
    required, scheduled, nodes = set(), set(), []
    def visit(name):
        if not name or name in required: return
        required.add(name)
        node = producers.get(name)
        if node is None or id(node) in scheduled: return
        for dep in node.input: visit(dep)
        scheduled.add(id(node))
        nodes.append(node)
    for end in graph.output: visit(end.name)
    if id(custom) not in scheduled: raise ValueError("Partition output is not consumed")
    # Only prune initializers/value_info; public graph I/O is an unchanged contract.
    nodes = [custom if n is old else n for n in graph.node
             if (n is old and id(custom) in scheduled) or id(n) in scheduled]
    init = [v for v in graph.initializer if v.name in required]
    infos = [v for v in graph.value_info if v.name in required and v.name != output]
    if output not in {v.name for v in graph.output}:
        infos.append(helper.make_tensor_value_info(output, TensorProto.FLOAT, out_shape))
    for seq, values in [(graph.node, nodes), (graph.initializer, init), (graph.value_info, infos)]:
        del seq[:]
        seq.extend(values)
    if all(imp.domain != DOMAIN for imp in model.opset_import):
        model.opset_import.append(helper.make_opsetid(DOMAIN, 1))

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source",type=Path)
    p.add_argument("dest",type=Path)
    p.add_argument("--tokens",type=int,default=16)
    args = p.parse_args()
    m = onnx.load(args.source)
    replace_region(m,[ENC_IN],ENC_OUT,[1,args.tokens,512],"encoder.dla",[[1,args.tokens,128]])
    onnx.checker.check_model(m)
    onnx.save(m,args.dest)
    print(f"{len(m.graph.node)} nodes remain; saved to {args.dest}")
