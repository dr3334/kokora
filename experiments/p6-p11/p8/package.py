"""Stage isolated graphs; share identical immutable weights across conditions."""
import hashlib
import json
import shutil
import onnx
import numpy as np
from onnx import helper as h, numpy_helper as nh, external_data_helper as ext
from host import H, ROOT, Q, MODELS, ORIGINAL, REF, save, cut, qparams

STAGE = H / "stage"
STATIC = H / "static"
CASES = [r for r in REF if r["split"] == "test"] + [
    dict(id=r["case"], **{k: v for k, v in r.items() if k != "case"})
    for r in json.loads((Q / "split6/fresh.json").read_text(encoding="utf-8"))
]


def change(m, port):
    hits = []
    def visit(g):
        for n in g.node:
            for a in n.attribute:
                if a.type == onnx.AttributeProto.GRAPH:
                    visit(a.g)
        new = []
        for n in g.node:
            if n.domain != "org.kokora.neuron":
                new.append(n)
                continue
            if n.op_type != "NeuronRun4" or len(n.input) != 4 or len(n.output) != 1:
                raise ValueError(n.op_type)
            hits.append(n.name)
            n.op_type = "NeuronRun4Int8"
            for a in n.attribute:
                if a.name == "archive":
                    a.s = b"bucket.dla"
            for i, d in enumerate(port["inputs"]):
                (sc,), (z,) = d["scale"], d["zero_point"]
                ident = "p8_strict_in" + str(i)
                g.initializer.extend([nh.from_array(np.float32(sc), ident + "_scale"),
                                      nh.from_array(np.int8(z), ident + "_zero")])
                new.append(h.make_node("QuantizeLinear", [n.input[i], ident + "_scale", ident + "_zero"], [ident]))
                n.input[i] = ident
            old = n.output[0]
            n.output[0] = "p8_strict_result"
            new.append(n)
            (sc,), (z,) = port["outputs"][0]["scale"], port["outputs"][0]["zero_point"]
            g.initializer.extend([nh.from_array(np.float32(sc), "p8_strict_out_scale"),
                                  nh.from_array(np.int8(z), "p8_strict_out_zero")])
            new.append(h.make_node("DequantizeLinear", ["p8_strict_result", "p8_strict_out_scale", "p8_strict_out_zero"], [old]))
        del g.node[:]
        g.node.extend(new)
    visit(m.graph)
    if len(hits) != 1:
        raise ValueError(f"Expected one spectral handoff, got {hits}")


def prepare_graphs():
    STATIC.mkdir(exist_ok=True)
    STAGE.mkdir(exist_ok=True)
    for row in CASES:
        case = row["id"]
        src = Q / ("corpus" if case.startswith("test") else "split6") / case
        dst = STAGE / "inputs" / case
        dst.mkdir(parents=True, exist_ok=True)
        for f in ("input_ids.bin", "speed.bin", "style.bin"):
            shutil.copyfile(src / f, dst / f)
        row["tokens"] = (dst / "input_ids.bin").stat().st_size // 8
        row["samples"] = row["d"] * 600
    save(STATIC / "device-cases.json", CASES)
    spectral = Q / "phone/bucket.onnx"
    strict_path = Q / "reciprocal-strict.tflite"
    strict_recal = MODELS / "strict_recal.tflite"
    items = {"cpu": (ORIGINAL, None), "float": (spectral, None),
             "strict": (spectral, strict_path), "strict_recal": (spectral, strict_recal)}
    indexes = {}
    external_summary = {}
    with (STAGE / "weights.data").open("wb") as f:
        for key, (src, quantized) in items.items():
            m = onnx.load(src)
            port = qparams(quantized) if quantized else None
            if port:
                change(m, port)
            total = count = 0
            for t in ext._get_all_tensors(m):
                if len(t.raw_data) < 1024:
                    continue
                raw = t.raw_data
                # Content ID matches exact serialized tensor buffers between models.
                ident = hashlib.sha256(raw).digest()
                index = indexes.get(ident)
                if index is None:
                    offset = f.tell()
                    f.write(raw)
                    indexes[ident] = offset
                    total += len(raw)
                else:
                    offset = index
                ext.set_external_data(t, "weights.data", offset=offset, length=len(raw))
                t.ClearField("raw_data")
                count += 1
            fname = STAGE / (key + ".onnx")
            onnx.save(m, fname)
            external_summary[key] = dict(serialized=src.relative_to(ROOT).as_posix(), externalized_tensor_count=count,
                                         new_weight_bytes=total, ports=port)
            print(key, count, total, flush=True)
            del m
    for key in items:
        onnx.checker.check_model(str(STAGE / (key + ".onnx")))
    save(STATIC / "graph-layout.json", external_summary)
    for key, path in (("strict", strict_path), ("strict_recal", strict_recal)):
        d = STAGE / "spectral" / key
        d.mkdir(parents=True, exist_ok=True)
        inputs = qparams(path)["inputs"]
        for case in ("test0", "test1"):
            for i, (v, a) in enumerate(zip(cut(Q / "corpus" / case), inputs, strict=True)):
                q = np.clip(np.rint(v / a["scale"][0]) + a["zero_point"][0], -128, 127).astype("i1")
                q.tofile(d / f"{case}-{i}.i8")


if __name__ == "__main__":
    prepare_graphs()
