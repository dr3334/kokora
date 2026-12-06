"""Read graph sizes and count streamed encoder Conv/MatMul MACs, not host timings."""

import collections
import json
import math
import tempfile
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort

HERE = Path(__file__).resolve().parent
MODEL = HERE.parents[1] / "models" / "zipformer-small-bilingual-zh-en-2023-02-16"
MAC_OPS = ("Conv", "MatMul", "MatMulInteger")


def dims_of(shape_dict):
    return next(iter(shape_dict.values()))


def macs_for(op, ins, outs):
    result_elements = math.prod(dims_of(outs[0]))
    if op == "Conv":
        # ONNX weight is [output_channels, input_channels/group, ...kernel].
        return result_elements * math.prod(dims_of(ins[1])[1:])
    return result_elements * dims_of(ins[0])[-1]


def encoder_macs(path, ops, metadata):
    with tempfile.TemporaryDirectory() as temp:
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        opts.enable_profiling = True
        opts.profile_file_prefix = str(Path(temp) / "shapes")
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
        ses = ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])
        dtype = {"tensor(float)": np.float32, "tensor(int64)": np.int64}
        feeds = {v.name: np.zeros([1 if d == "N" else d for d in v.shape], dtype=dtype[v.type])
                 for v in ses.get_inputs()}
        ses.run(None, feeds)
        rows = json.loads(Path(ses.end_profiling()).read_text(encoding="utf-8"))
    n = collections.Counter()
    macs = collections.Counter()
    for row in rows:
        if row.get("cat") != "Node":
            continue
        a = row["args"]
        op = a.get("op_name")
        if op in MAC_OPS:
            n[op] += 1
            macs[op] += macs_for(op, a["input_type_shape"], a["output_type_shape"])
    if any(n[op] != ops[op] for op in MAC_OPS):
        raise ValueError(f"Did not cover all Conv/MatMul nodes: {path.name}, {n}")
    steps = math.ceil(3000 / int(metadata["decode_chunk_len"]))
    return {"core_nodes_captured": n, "MACs_per_chunk_by_op": macs,
            "chunk_steps_per_30s_nominal": steps, "MACs_per_30s_by_op": {op: count * steps for op, count in macs.items()},
            "GMACs_per_30s_nominal": sum(macs.values()) * steps / 1e9}


def main():
    records = {}
    for file in sorted(MODEL.glob("*.onnx")):
        m = onnx.load(file)
        g = m.graph
        metadata = {row.key: row.value for row in m.metadata_props}
        ops = collections.Counter(n.op_type for n in g.node)
        init_elements = collections.Counter()
        for init in g.initializer:
            init_elements[onnx.TensorProto.DataType.Name(init.data_type)] += math.prod(init.dims)
        port = lambda v: {
            "name": v.name,
            "dtype": onnx.TensorProto.DataType.Name(v.type.tensor_type.elem_type),
            "shape": [d.dim_value if d.HasField("dim_value") else d.dim_param for d in v.type.tensor_type.shape.dim],
        }
        record = {"file_bytes": file.stat().st_size, "opset": {x.domain or "onnx": x.version for x in m.opset_import},
                  "metadata": metadata, "nodes_by_operator": ops, "initializer_elements_by_dtype": init_elements,
                  "inputs": [port(v) for v in g.input], "outputs": [port(v) for v in g.output]}
        if file.name.startswith("encoder"):
            record["logical_core_compute"] = encoder_macs(file, ops, metadata)
        records[file.name] = record
    if len(records) != 5:
        raise ValueError("Expected 5 ONNX graphs")
    output = {"onnx_version": onnx.__version__, "shape_capture_ort_version": ort.__version__,
              "scope": "Host shapes only; Conv/MatMul/MatMulInteger batch=1; 100 Hz frames, 32 frame step, 94 nominal steps/30 s. "
                       "Excludes other ops, decoder/joiner and runtime fusions. Initializers are not trainable-parameter counts.",
              "graphs": records}
    (HERE / "onnx-graphs.json").write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    for name, record in records.items():
        print(name, record["file_bytes"], record["initializer_elements_by_dtype"], record.get("logical_core_compute"))


if __name__ == "__main__":
    main()
