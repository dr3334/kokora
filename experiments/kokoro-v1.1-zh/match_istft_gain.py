"""Match upstream iSTFT gain without changing the NP7 DLA compiler outputs."""
import argparse
import hashlib
import os
from pathlib import Path

import numpy as np
import onnx
from onnx import helper, numpy_helper

from build_np7 import CAPS, HERE, dump


def corrected(original, output):
    model = onnx.load(original)
    graph = model.graph
    node, = (n for n in graph.node if "waveform" in n.output)
    node.output[list(node.output).index("waveform")] = "zh11/pre_gain_waveform"
    scalar = "zh11/official_istft_gain"
    graph.initializer.append(numpy_helper.from_array(np.array(2 / 3, dtype=np.float32), scalar))
    graph.node.append(helper.make_node("Mul", ["zh11/pre_gain_waveform", scalar], ["waveform"],
                                       name="zh11/match_official_istft_gain"))
    onnx.checker.check_model(model)
    onnx.save(model, output)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("compiled", type=Path)
    p.add_argument("corrected", type=Path)
    args = p.parse_args()
    src, dest = args.compiled.resolve(), args.corrected.resolve()
    if not all(v.is_relative_to(HERE) for v in (src, dest)):
        p.error("Keep both candidates inside the experiment")
    dest.mkdir(parents=True, exist_ok=False)
    for cap in CAPS:
        file = f"generator_{cap}.dla"
        os.link(src / file, dest / file)
    new_assets = {}
    for filename in ("smart.onnx", "cpu-smart.onnx"):
        target = dest / filename
        corrected(src / filename, target)
        with target.open("rb") as f:
            new_assets[filename] = dict(bytes=target.stat().st_size,
                                        sha256=hashlib.file_digest(f, "sha256").hexdigest())
    dump(dest / "assets.json", {
        "stitched_onnx": new_assets,
        "float32_waveform_gain": float(np.float32(2 / 3)),
        "unchanged_archives_and_source": str((src / "assets.json").relative_to(HERE)),
    })


if __name__ == "__main__":
    main()
