"""Replace Kokoro's exported dense alignment with a shared frame-to-token index."""
from onnx import ModelProto, TensorProto as T, helper as h, numpy_helper as nh


def _references(nodes):
    """Include captures inside ONNX If branches as well as ordinary operands."""
    for node in nodes:
        yield from node.input
        for attr in node.attribute:
            graphs = [attr.g] if attr.type == attr.GRAPH else attr.graphs
            for graph in graphs:
                yield from _references(graph.node)
                yield from (output.name for output in graph.output)


def rewrite_gather_alignment(model: ModelProto) -> ModelProto:
    """Rewrite the known batch-1 export in place, before smart's duration gate.

    For nonnegative model durations and finite FP32 features within renderable lengths,
    each output column reads one input column, just as in the one-hot matmul.
    """
    if not any(imp.domain == "" and imp.version >= 18 for imp in model.opset_import):
        raise ValueError("Gather alignment requires ONNX opset 18 or newer")
    g = model.graph
    producers = {output: node for node in g.node for output in node.output if output}
    weights = {tensor.name: tensor for tensor in g.initializer}
    duration = "/encoder/Gather_output_0"
    prosody = "/encoder/Transpose_output_0"
    asr = "/encoder/text_encoder/Transpose_2_output_0"

    tensors = {v.name: v.type.tensor_type for v in [*g.input, *g.value_info]}
    for name, dtype, rank, channels in [(duration, T.INT64, 1, None),
                                        (prosody, T.FLOAT, 3, 640), (asr, T.FLOAT, 3, 512)]:
        layout = tensors.get(name)
        if (layout is None or layout.elem_type != dtype or len(layout.shape.dim) != rank or
                (channels is not None and layout.shape.dim[1].dim_value != channels)):
            raise ValueError(f"Unexpected Kokoro alignment tensor layout at {name}")

    def name(suffix):
        return "/encoder/" + suffix + "_output_0"

    def expect(suffix, op, inputs, **attrs):
        out = name(suffix)
        node = producers.get(out)
        if (node is None or node.domain or node.op_type != op or list(node.output) != [out] or
                len(node.input) != len(inputs) or
                {a.name: h.get_attribute_value(a) for a in node.attribute} != attrs):
            raise ValueError(f"Unexpected Kokoro alignment operator at {out}: expected {op}")
        for actual, expected in zip(node.input, inputs):
            if isinstance(expected, str):
                ok = actual == expected
            else:
                # Constants can be renamed or folded into an initializer.
                tensor = weights.get(actual)
                if tensor is None:
                    constant = producers.get(actual)
                    if constant is not None and constant.op_type == "Constant":
                        tensor = next((a.t for a in constant.attribute if a.name == "value"), None)
                ok = tensor is not None and nh.to_array(tensor).tolist() == expected
            if not ok:
                raise ValueError(f"Unexpected Kokoro alignment input at {out}: {actual}")
        return out

    ends = expect("CumSum", "CumSum", [duration, 0])
    total = expect("Cast_1", "Gather", [ends, -1], axis=0)
    frames = expect("Range", "Range", [0, total, 1])
    row = expect("Unsqueeze", "Unsqueeze", [frames, [0]])
    row_float = expect("Cast_3", "Cast", [row], to=T.FLOAT)
    trimmed = expect("Slice_1", "Slice", [ends, [0], [-1], [0], [1]])
    trimmed_float = expect("Cast_2", "Cast", [trimmed], to=T.FLOAT)
    starts = expect("Concat", "Concat", [[0.0], trimmed_float], axis=0)
    start_col = expect("Unsqueeze_1", "Unsqueeze", [starts, [1]])
    end_col = expect("Unsqueeze_2", "Unsqueeze", [ends, [1]])
    after_start = expect("GreaterOrEqual", "GreaterOrEqual", [row_float, start_col])
    before_end = expect("Less", "Less", [row, end_col])
    inside = expect("And", "And", [after_start, before_end])
    dense = expect("Cast_4", "Cast", [inside], to=T.FLOAT)
    expand = {
        expect("MatMul", "MatMul", [prosody, dense]): prosody,
        expect("MatMul_1", "MatMul", [asr, dense]): asr,
    }
    drop = {frames, row, row_float, trimmed, trimmed_float, starts,
            start_col, end_col, after_start, before_end, inside, dense}
    public = {v.name for v in [*g.input, *g.output]}
    other_nodes = [n for n in g.node if not drop.intersection(n.output) and
                   not expand.keys() & set(n.output)]
    if drop & (public | set(_references(other_nodes))):
        raise ValueError("Dense alignment has consumers outside the two Kokoro expansions")

    # At frame f, count ends <= f. This is the token whose [start, end)
    # contains f. Pad by one bin for the last end (=d), then discard it.
    # Addition handles coincident boundaries (zero-duration tokens) as well.
    prefix = "sparse_alignment/"
    if any(s.startswith(prefix) for s in producers.keys() | weights.keys() | public):
        raise ValueError("Sparse alignment names already in use")

    new_weights = []
    def const(suffix, shape, values):
        out = prefix + suffix
        new_weights.append(h.make_tensor(out, T.INT64, shape, values))
        return out

    zero = const("zero", [], [0])
    one = const("one", [], [1])
    first = const("first", [1], [0])
    last = const("last", [1], [-1])
    sparse = []
    def add(op, inputs, suffix, **attrs):
        out = prefix + suffix
        sparse.append(h.make_node(op, inputs, [out], name=out, **attrs))
        return out

    padded = add("Add", [total, one], "padded_frames")
    shape = add("Unsqueeze", [padded, first], "padded_shape")
    counts = add("ConstantOfShape", [shape], "empty_counts", value=h.make_tensor("zero", T.INT64, [1], [0]))
    ends_shape = add("Shape", [ends], "ends_shape")
    values = add("ConstantOfShape", [ends_shape], "ones", value=h.make_tensor("one", T.INT64, [1], [1]))
    changes = add("ScatterElements", [counts, ends, values], "changes", axis=0, reduction="add")
    index_with_sentinel = add("CumSum", [changes, zero], "index_with_sentinel")
    index = add("Slice", [index_with_sentinel, first, last], "index")

    replaced, removed_inputs = [], set()
    for node in g.node:
        out = node.output[0] if node.output else ""
        if out == frames:
            replaced.extend(sparse)
        if out in drop:
            removed_inputs.update(node.input)
        elif out in expand:
            replaced.append(h.make_node("Gather", [expand[out], index], [out],
                                        name=prefix + node.name.rsplit("/", 1)[-1], axis=2))
        else:
            replaced.append(node)
    live = public | set(_references(replaced))
    initializers = [tensor for tensor in g.initializer
                    if tensor.name not in removed_inputs or tensor.name in live]
    info = [v for v in g.value_info if v.name not in drop and
            (v.name not in weights or v.name not in removed_inputs or v.name in live)]
    for seq, values in [(g.node, replaced), (g.initializer, initializers + new_weights),
                        (g.value_info, info)]:
        del seq[:]
        seq.extend(values)
    return model
