"""Check the actual duration and archive selectors, without running a vocoder on the host."""
import argparse
import json

import numpy as np
import onnx
from onnx import TensorProto as T, helper as h, numpy_helper as nh
import onnxruntime as ort

from build import CAPS, ZH, inputs


def check(path):
    model = onnx.load(path)
    graph = model.graph
    abi = json.loads((ZH / "release-abi.json").read_text(encoding="utf-8"))
    weights = {v.name: v for v in graph.initializer}
    assert nh.to_array(weights["zh11/official_istft_gain"]) == np.float32(2 / 3)
    assert set(weights) <= set(inputs(graph.node))
    gate, = (n for n in graph.node if n.name == "render_or_split")
    render, = (a.g for a in gate.attribute if a.name == "then_branch")
    assert not any(n.name == "choose_late_backend" for n in render.node)
    caps = []

    def tag(branch):
        # Retain the original If chain. Replace the *bodies* of the checked archive
        # branches with their physical capacity as an observable result.
        if branch.name != "bucket_hw":
            select = branch.node[-1]
            assert select.op_type == "If"
            for attr in select.attribute:
                tag(attr.g)
            return
        op = branch.node[0]
        attrs = {a.name: h.get_attribute_value(a) for a in op.attribute}
        cap = attrs["capacity"]
        half = cap == 200 or cap not in CAPS
        assert op.domain == "org.kokora.neuron" and list(op.input) == abi["inputs"]
        assert op.op_type == ("NeuronRunBucketFp16" if half else "NeuronRunBucket")
        assert attrs["archive"] == f"generator_{cap}.dla".encode()
        assert attrs["out_shape"] == ([1, 1, cap*120, 5] if cap == 65 else [1, 22, cap*120+1])
        caps.append(cap)
        del branch.node[:]
        branch.node.append(h.make_node("Constant", [], [branch.output[0].name],
                                       value=h.make_tensor("capacity", T.FLOAT, [1, 1], [cap])))

    tag(render)
    assert set(CAPS) <= set(caps) and len(set(caps)) == len(caps)
    start = next(i for i, n in enumerate(render.node) if n.name.startswith("kokora_bucket_"))
    del render.node[:start]
    del render.value_info[:]
    start = next(i for i, n in enumerate(graph.node) if "smart/sum" in n.output)
    end = next(i for i, n in enumerate(graph.node) if n.name == "render_or_split")
    probe = h.make_graph(
        graph.node[start:end+1], "route",
        [h.make_tensor_value_info(name, dtype, shape) for name, dtype, shape in (
            (abi["duration"], T.INT64, [None]), (abi["inputs"][0], T.FLOAT, [1, 512, None]),
            (abi["inputs"][1], T.FLOAT, [1, 22, None]))],
        [h.make_tensor_value_info(gate.output[0], T.FLOAT, [1, None])])
    probe.initializer.extend(weights[name] for name in sorted(set(inputs(probe.node)) & set(weights)))
    test = h.make_model(probe, ir_version=model.ir_version, opset_imports=list(model.opset_import))
    onnx.checker.check_model(test)
    session = ort.InferenceSession(test.SerializeToString(), providers=["CPUExecutionProvider"])
    for d in range(1, 201):
        feed = {abi["duration"]: np.array([d], np.int64),
                abi["inputs"][0]: np.zeros((1, 512, 2*d), np.float32),
                abi["inputs"][1]: np.zeros((1, 22, 120*d+1), np.float32)}
        assert session.run(None, feed)[0].item() == min(c for c in caps if c >= d)
    for invalid in ([201], [100, 101], [0, 5], [-1, 4]):
        feed[abi["duration"]] = np.array(invalid, np.int64)
        assert session.run(None, feed)[0].shape == (1, 0)
    print(f"{path}: {sorted(caps)}; 200 routes and 4 duration rejections passed")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("graphs", nargs="+")
    for graph_path in p.parse_args().graphs:
        check(graph_path)
