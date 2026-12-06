"""Read Conv2D weight storage fields from MNN 3.6.2 FlatBuffers (no tensor copies)."""
from collections import Counter
import json
import mmap
from pathlib import Path
import struct

BASE = Path(__file__).resolve().parent
MNN_FP32 = BASE.parents[1] / "zipformer-titan1-alt/mnn/package/model"


class Buffer:
    def __init__(self, data):
        self.data = data

    def val(self, fmt, addr):
        return struct.unpack_from("<" + fmt, self.data, addr)[0]

    def field(self, table, index):
        vtable = table - self.val("i", table)
        entry = 4 + index * 2
        offset = self.val("H", vtable + entry) if entry < self.val("H", vtable) else 0
        return table + offset if offset else None

    def ptr(self, addr):
        return addr + self.val("I", addr)

    def number(self, table, index, fmt="i"):
        addr = self.field(table, index)
        return self.val(fmt, addr) if addr is not None else 0

    def table_at(self, table, index):
        addr = self.field(table, index)
        return self.ptr(addr) if addr is not None else None

    def vector(self, table, index):
        addr = self.table_at(table, index)
        return (self.val("I", addr), addr + 4) if addr is not None else (0, 0)

    def tables(self, table, index):
        length, start = self.vector(table, index)
        return (self.ptr(start + 4 * i) for i in range(length))

    def string(self, table, index):
        length, start = self.vector(table, index)
        return self.data[start:start + length].decode("utf-8")


def inspect(model):
    with model.open("rb") as file, mmap.mmap(file.fileno(), 0, access=mmap.ACCESS_READ) as data:
        fb = Buffer(data)
        net = fb.ptr(0)
        paths = [("", net, 3)]  # Net.oplists
        paths += [(fb.string(subgraph, 0), subgraph, 4) for subgraph in fb.tables(net, 10)]
        rows = []
        for graph_name, table, op_index in paths:
            for op in fb.tables(table, op_index):
                if fb.number(op, 1, "B") != 9:  # Op.main_type == Convolution2D
                    continue
                conv = fb.table_at(op, 2)
                common = fb.table_at(conv, 0)
                quant = fb.table_at(conv, 3)
                weight = fb.vector(conv, 1)[0]
                codes = fb.number(quant, 2) if quant else 0
                blob_length = fb.vector(quant, 0)[0] if quant else 0
                storage = ("fp32" if weight else "no_inline_weights") if not codes else {
                    1: "idst_quantized", 2: "idst_sparse", 3: "fp16", 4: "int8_raw"
                }.get(codes, f"unknown_{codes}")
                rows.append({
                    "subgraph": graph_name, "op": fb.string(op, 3),
                    "input_channels": fb.number(common, 11), "output_channels": fb.number(common, 10),
                    "storage": storage, "fp32_weight_elements": weight, "encoded_bytes": blob_length,
                    "alpha_fp32_elements": fb.vector(quant, 1)[0] if quant else 0,
                    "alpha_fp16_elements": fb.vector(quant, 14)[0] if quant else 0,
                    "amax_or_bits": fb.number(quant, 7) if quant else 0,
                    "activation_scale_flag": bool(fb.number(quant, 10, "B")) if quant else False,
                })
    return rows


def main():
    variants = ["w8-encoder", "half-weights", "w8-ffn", "w8-mid-ffn"]
    models = {"fp32": MNN_FP32 / "encoder.mnn"}
    models.update({name: BASE / name / "package/model/encoder.mnn" for name in variants})
    result = {}
    for name, model in models.items():
        rows = inspect(model)
        counts = dict(Counter(row["storage"] for row in rows))
        byte_size = model.stat().st_size
        result[name] = {"encoder_bytes": byte_size, "storage_counts": counts, "ops": rows}
        print(name, byte_size, counts)
        expected_counts = {
            "fp32": {"fp32": 185},
            "w8-encoder": {"idst_quantized": 185},
            "half-weights": {"fp16": 185},
            "w8-ffn": {"fp32": 155, "idst_quantized": 30},
            "w8-mid-ffn": {"fp32": 179, "idst_quantized": 6},
        }[name]
        if counts != expected_counts:
            raise RuntimeError(f"{name} serialized storage inventory mismatch: {counts}")
        quantized = [row for row in rows if row["storage"] == "idst_quantized"]
        if any(row["amax_or_bits"] != 8 for row in quantized):
            raise RuntimeError(f"{name} unexpectedly contains a non-W8 Conv2D")
        if name.endswith("-ffn"):
            params = json.loads((BASE / name / "layers.json").read_text(encoding="utf-8-sig"))
            layers = params["algo"][0]["quantParams"]["layer"]
            expected = {x["opName"] for x in layers if x["weight"][0]["bits"] == 8}
            actual = {row["op"] for row in quantized}
            if expected != actual:
                raise RuntimeError(f"{name} serialized W8 layer mismatch: {expected ^ actual}")
        if any(row["activation_scale_flag"] for row in rows):
            raise RuntimeError(f"{name} unexpectedly declares a statically quantized Conv2D")
    (BASE / "weight-inventory.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
