"""Emit a small, asymmetric two-in two-out test and its exact answers."""

from pathlib import Path
import sys

import numpy as np
import onnx
from onnx import helper as h, TensorProto as tp

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "encoder"))
from tflite_graph import Graph

out = HERE / "probe"
out.mkdir(exist_ok=True)
g = Graph()
shape = [1, 64]
x, z = g.tensor("x", shape), g.tensor("z", shape)
w = g.const("w", np.eye(64, dtype=np.float32))
n = g.const("n", -np.eye(64, dtype=np.float32))
zero = g.const("bias", np.zeros(64, dtype=np.float32))
y = g.op("FULLY_CONNECTED", [x, w, zero], shape, "FullyConnected", name="y")
v = g.op("FULLY_CONNECTED", [z, n, zero], shape, "FullyConnected", name="v")
(out / "probe.tflite").write_bytes(g.finish([x, z], [y, v]))

value = lambda name: h.make_tensor_value_info(name, tp.FLOAT, shape)
node = h.make_node("NeuronPartition", ["x", "z"], ["y", "v"], domain="kokora",
                   archive="probe.dla", output_shapes="1,64;1,64")
model = h.make_model(h.make_graph([node], "probe", [value("x"), value("z")], [value("y"), value("v")]),
                     opset_imports=[h.make_opsetid("", 17), h.make_opsetid("kokora", 1)], ir_version=8)
onnx.checker.check_model(model)
onnx.save(model, out / "probe.onnx")
inputs = [np.arange(64, dtype=np.float32), np.arange(64, dtype=np.float32) + 117]
for i, data in enumerate(inputs):
    data.tofile(out / f"in-{i}.bin")
    (data if i == 0 else -data).tofile(out / f"reference-{i}.bin")
(out / "probe.tsv").write_text("f32 1,64\nf32 1,64\n", encoding="ascii")
