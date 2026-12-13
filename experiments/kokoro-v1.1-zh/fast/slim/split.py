"""Split a slim Smart graph at the three pre-padding edges for CPU / NP7 pipelining."""
import argparse
import json
from pathlib import Path

import onnx
from onnx import TensorProto as T, helper as h

from build import HERE, ZH, inputs

PORTS = ("acoustic", "excitation", "vocoder_style")
SHAPES = ([1, 512, None], [1, 22, None], [1, 128])


def walk(nodes):
    for n in nodes:
        yield n
        for attr in n.attribute:
            if attr.type == attr.GRAPH:
                yield from walk(attr.g.node)


def split(source, out):
    prefix = onnx.load(source)
    root = prefix.graph
    edges = json.loads((ZH / "release-abi.json").read_text(encoding="utf-8"))["inputs"]
    names = dict(zip(edges, PORTS, strict=True))
    ports = [h.make_tensor_value_info(k, T.FLOAT, s) for k, s in zip(PORTS, SHAPES)]
    gate, = (n for n in root.node if n.name == "render_or_split")
    render, = (a.g for a in gate.attribute if a.name == "then_branch")
    empty, = (a.g for a in gate.attribute if a.name == "else_branch")
    cut = next(i for i, n in enumerate(render.node) if n.name.startswith("kokora_bucket_"))
    gain = root.node[-1]
    if (gain.name != "zh11/match_official_istft_gain" or gain.input[0] != gate.output[0]
            or [p.name for p in root.output] != ["waveform", "token_durations"]):
        raise ValueError("Expected the gain-corrected slim Smart ABI")

    # Retain the actual nested selectors, PCM65 and per-archive spectral tails.
    gain.input[0] = render.output[0].name
    nodes = [*render.node[cut:], gain]
    for node in walk(nodes):
        for i, name in enumerate(node.input):
            if name in names:
                node.input[i] = names[name]
    used = set(inputs(nodes))
    weights = [x for x in root.initializer if x.name in used]
    tail = h.make_model(h.make_graph(nodes, "zh11_np7_tail", ports, [root.output[0]], weights),
                        opset_imports=list(prefix.opset_import), ir_version=prefix.ir_version)
    onnx.checker.check_model(tail)

    # Change only the outputs of the existing gate. Invalid/oversize spans still
    # return durations, but no acoustic or excitation frames to submit.
    del root.node[-1]
    del render.node[cut:]
    del render.output[:]
    empty.Clear()
    empty.name = "durations_only"
    for i, (edge, shape) in enumerate(zip(edges, SHAPES, strict=True)):
        render.output.append(h.make_tensor_value_info(edge, T.FLOAT, shape))
        zero_shape = [d or 0 for d in shape]
        name = f"empty/{PORTS[i]}"
        empty.node.append(h.make_node("Constant", [], [name], value=h.make_tensor(
            name, T.FLOAT, zero_shape, [0.] * 128 if i == 2 else [])))
        empty.output.append(h.make_tensor_value_info(name, T.FLOAT, zero_shape))
    gate.output[:] = PORTS
    duration = root.output[1]
    del root.output[:]
    root.output.extend([ports[0], duration, *ports[1:]])
    live = set(inputs(root.node))
    for i in reversed(range(len(root.initializer))):
        if root.initializer[i].name not in live:
            del root.initializer[i]
    onnx.checker.check_model(prefix)

    kernels = [n for n in walk(tail.graph.node) if n.domain == "org.kokora.neuron"]
    if not kernels or any(tuple(n.input) != PORTS for n in kernels):
        raise ValueError("Unexpected NP7 cut")
    if [n.op_type for n in walk(root.node) if n.domain] != ["ParallelStft20"]:
        raise ValueError("Unexpected CPU prefix")
    # Only scalar or tiny shape constants may be shared. Never duplicate a weight bank.
    shared = [x for x in weights if x.name in live]
    if any(x.ByteSize() > 256 for x in shared):
        raise ValueError("Large initializer needed on both sides of the cut")
    out.mkdir(parents=True, exist_ok=False)
    for name, model in (("prefix", prefix), ("tail", tail)):
        path = out / f"{name}.onnx"
        onnx.save(model, path)
        print(f"{path}: {path.stat().st_size:,} bytes")
    print(f"{len(kernels)} packed archives, {sum(len(x.raw_data) for x in shared)} shared raw bytes")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, default=HERE / "build/five.onnx")
    p.add_argument("--out", type=Path, default=HERE / "build/pipeline")
    args = p.parse_args()
    split(args.source, args.out)
