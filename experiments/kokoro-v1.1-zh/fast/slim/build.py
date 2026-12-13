"""Build a strict, duration-gated v1.1-zh NP7 graph without the dormant CPU vocoder."""
import argparse
import json
from pathlib import Path
import sys
import tempfile

import onnx

HERE = Path(__file__).resolve().parent
ZH = HERE.parents[1]
ROOT = ZH.parents[1]
sys.path[:0] = [str(ZH), *(str(ROOT / d) for d in ("hybrid", "cpuopt", "segmentation"))]

from build_np7 import CAPS
from gate import duration_gate
from guard_vocoder import guard
from match_istft_gain import corrected
from rewrite import rewrite_parallel_stft


def inputs(nodes):
    """Include captures from nested If branches, not just explicit top-level inputs."""
    for node in nodes:
        yield from node.input
        for attr in node.attribute:
            if attr.type == attr.GRAPH:
                yield from inputs(attr.g.node)


def strict_buckets(model, caps):
    graph = model.graph
    guard(model, ZH / "np7-candidate/bucket-fold", bind_style=False, bucket_min=1,
          capacities=caps, named=True, half_caps=set(caps).difference(CAPS) | {200},
          pcm_caps=(65,), packed=True)
    # The enclosing duration_gate rejects oversize spans before doing any acoustic work.
    # The final D200 packed kernel checks all three shapes, evenness, nonempty d <= 200
    # and 120*d+1 excitation BEFORE a DLA run. Invalid inputs fail, never render on CPU.
    outer = graph.node[-1]
    if outer.name != "choose_late_backend" or list(outer.output) != ["waveform"]:
        raise ValueError("Unexpected v1.1 Smart output")
    hw, = (a.g for a in outer.attribute if a.name == "then_branch")
    select, = hw.node
    if select.op_type != "If" or select.output[0] != hw.output[0].name:
        raise ValueError("Missing bucket selection")
    select.output[0] = "waveform"
    outer.CopyFrom(select)
    # No consumer of the outermost predicate remains. Keep the D200 lengths used for
    # slicing the spectrum. Discard only generated routing nodes and unused weights.
    used = set()
    for i in reversed(range(len(graph.node))):
        node = graph.node[i]
        if node.name.startswith("kokora_bucket_200/") and not used.intersection(node.output):
            del graph.node[i]
        else:
            used.update(inputs([node]))
    for i in reversed(range(len(graph.initializer))):
        if graph.initializer[i].name not in used:
            del graph.initializer[i]


def build(out, extras):
    caps = sorted({*CAPS, *extras})
    if any(d < 1 or d > 200 or d in CAPS for d in extras):
        raise ValueError(f"Extra FP16 spectrum capacities must be within 1..200 and outside {CAPS}")
    abi = json.loads((ZH / "release-abi.json").read_text(encoding="utf-8"))
    model = onnx.load(ZH / "export/model.onnx")
    rewrite_parallel_stft(model)
    strict_buckets(model, caps)
    duration_gate(model, duration=abi["duration"])
    out.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as scratch:
        intermediate = Path(scratch) / "raw.onnx"
        onnx.save(model, intermediate)
        corrected(intermediate, out)
    print(f"{out.name}: {caps}, {out.stat().st_size:,} bytes", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--extra", type=int, nargs="+", default=[], help="Additional FP16 spectrum archives")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.suffix != ".onnx" or args.out.exists():
        parser.error("Provide an unused .onnx path")
    build(args.out, args.extra)
