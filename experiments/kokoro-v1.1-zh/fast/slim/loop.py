"""Compact the twelve shared ALBERT layers of Titan's optimized prefix, metadata only."""
import argparse
from pathlib import Path

import onnx
from onnx import helper as h, TensorProto as T

from build import HERE, inputs


def signature(nodes, weights):
    # Normalize local names, not layer dependencies or weight references. Only
    # ORT's inline copies of the same transpose permutation differ between layers.
    local = {nodes[0].input[0]: "hidden"}
    for i, n in enumerate(nodes):
        if len(n.output) != 1:
            raise ValueError(f"Unexpected multi-output layer node: {n.name}")
        args = []
        for name in n.input:
            if name.startswith("const_transpose_optimizer"):
                w = weights[name]
                if w.external_data or w.data_type != T.INT64 or list(w.dims) != [4]:
                    raise ValueError(f"Unexpected permutation: {name}")
                args.append((w.raw_data, tuple(w.int64_data)))
            else:
                args.append(local.get(name, name))
        yield n.domain, n.op_type, args, {a.name: a for a in n.attribute}
        local[n.output[0]] = i


def external_as_inputs(model):
    """Validate a structural copy without loading the device-only packed.data."""
    clone = onnx.ModelProto()
    clone.CopyFrom(model)
    g = clone.graph
    for i in reversed(range(len(g.initializer))):
        w = g.initializer[i]
        if w.data_location == T.EXTERNAL:
            g.input.append(h.make_tensor_value_info(w.name, w.data_type, w.dims))
            del g.initializer[i]
    return clone


def compact(src, out):
    if out.exists():
        raise FileExistsError(out)
    m = onnx.load(src, load_external_data=False)
    g = m.graph
    weights = {x.name: x for x in g.initializer}
    names = [n.name for n in g.node]
    start = names.index("/encoder/bert/encoder/embedding_hidden_mapping_in/Add") + 1
    end = names.index("/encoder/bert_encoder/MatMul")
    # The attention mask is computed once from token shape, interleaved into layer 1.
    a = names.index("/encoder/bert/ConstantOfShape")
    b = names.index("/encoder/bert/Where_2") + 1
    mask = g.node[a:b]
    cells = g.node[start:a] + g.node[b:end]
    if len(cells) != 12 * 60:
        raise ValueError("Expected 12 optimized ALBERT cells of 60 nodes")
    ref = list(signature(cells[:60], weights))
    initial = g.node[start-1].output[0]
    previous = initial
    for layer in range(12):
        block = cells[60*layer:60*(layer+1)]
        if block[0].input[0] != previous:
            raise ValueError(f"Broken recurrence at layer {layer}")
        for i, (x, y) in enumerate(zip(ref, signature(block, weights), strict=True)):
            if x != y:
                raise ValueError(f"Different operator, attributes or dependency at layer {layer}, op {i}")
        previous = block[-1].output[0]
    internal = {n.output[0] for n in cells}
    outside = set(inputs([*g.node[:start], *mask, *g.node[end:]])) | {v.name for v in g.output}
    if internal & outside != {previous}:
        raise ValueError("Layer intermediates are visible outside ALBERT")

    body = cells[:60]
    for node in body:
        for i, name in enumerate(node.input):
            if name == initial:
                node.input[i] = "loop/hidden"

    def scalar(name, dtype):
        return h.make_tensor_value_info(name, dtype, [])

    def state(name):
        return h.make_tensor_value_info(name, T.FLOAT, [None, None, 768])

    loop_body = h.make_graph(
        [*body, h.make_node("Identity", ["loop/cond"], ["loop/next"])], "albert_shared",
        [scalar("loop/iter", T.INT64), scalar("loop/cond", T.BOOL), state("loop/hidden")],
        [scalar("loop/next", T.BOOL), state(body[-1].output[0])])
    loop = h.make_node("Loop", ["loop/count", "loop/enabled", initial], [previous],
                       name="albert_12", body=loop_body)
    g.initializer.extend([h.make_tensor("loop/count", T.INT64, [], [12]),
                          h.make_tensor("loop/enabled", T.BOOL, [], [True])])
    nodes = [*g.node[:start], *mask, loop, *g.node[end:]]
    del g.node[:]
    g.node.extend(nodes)
    internal.remove(previous)
    for i in reversed(range(len(g.value_info))):
        if g.value_info[i].name in internal:
            del g.value_info[i]
    live = set(inputs(g.node))
    for i in reversed(range(len(g.initializer))):
        w = g.initializer[i]
        if w.name.startswith("const_transpose_optimizer") and w.name not in live:
            del g.initializer[i]
    onnx.checker.check_model(external_as_inputs(m))
    # Write the protobuf itself: don't let ONNX relocate or rewrite external data.
    payload = m.SerializeToString()
    original = onnx.load(src, load_external_data=False).graph
    if original.input != g.input or original.output != g.output:
        raise ValueError("Prefix ABI changed")
    if [x for x in original.initializer if x.external_data] != [x for x in g.initializer if x.external_data]:
        raise ValueError("External weight metadata changed")
    with out.open("xb") as file:
        file.write(payload)
    print(f"{out}: {len(payload)} bytes, {len(original.node)} -> {len(g.node)} top-level nodes")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, default=HERE.parent / "build/flow-ready.onnx")
    p.add_argument("--out", type=Path, default=HERE / "build/loop.onnx")
    args = p.parse_args()
    compact(args.source, args.out)
