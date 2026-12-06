"""Measure canonical ONNX durations and produce one exact input fixture per physical bucket."""
import argparse
import json
import math
from pathlib import Path
import shutil

import numpy as np
import onnx
import onnxruntime as ort


HERE = Path(__file__).resolve().parent
DURATION = "/encoder/Gather_output_0"
SPEEDS = (1.0, .9, 1.1, .8, 1.2, .75, 1.35, .65, 1.5, 1.65)
BUCKETS = (32, 65, 128, 200)


def text_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def readonly_prefix(model_path, out=HERE):
    # Real v1.1-zh duration path. The vocoder need not run to measure d.
    model = onnx.load(model_path)
    assert any(DURATION in n.output for n in model.graph.node)
    if DURATION not in {x.name for x in (*model.graph.output, *model.graph.value_info)}:
        model.graph.value_info.append(onnx.helper.make_tensor_value_info(DURATION, onnx.TensorProto.INT64, ["L"]))
    sub = onnx.utils.Extractor(model).extract_model(["input_ids", "style", "speed"], [DURATION])
    dest = out / "duration-probe.onnx"
    onnx.checker.check_model(sub)
    onnx.save(sub, dest)
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 4
    return ort.InferenceSession(str(dest), sess_options=opts, providers=["CPUExecutionProvider"])


def prepare_chosen(fixture, cap, speed, d, durations, root=HERE):
    old = root / "cases" / fixture["name"]
    dest = root / "buckets" / f"d{cap}"
    for folder in ("onnx", "smart"):
        out = dest / folder
        out.mkdir(parents=True, exist_ok=True)
        for f in (old / folder).iterdir():
            if f.stem != "speed":
                shutil.copyfile(f, out / f.name)
        np.array([speed], dtype="<f4").tofile(out / "speed.bin")
        if folder == "onnx":
            np.save(out / "speed.npy", np.array([speed], dtype="<f4"), allow_pickle=False)
    entry = dict(fixture, capacity=cap, speed=speed, d=d, duration_frames=durations,
                 pcm_samples=d * 600, audio_seconds=d / 40,
                 validation="measured from exact v1.1-zh canonical ONNX duration prefix on ORT CPU host",
                 onnx_inputs_dir=f"buckets/d{cap}/onnx", smart_inputs_dir=f"buckets/d{cap}/smart")
    text_json(dest / "fixture.json", entry)
    return entry


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=HERE.parent / "export/model.onnx")
    parser.add_argument("--manifest", type=Path, help="Use prepared fixture manifest (prefers full mixed if present)")
    parser.add_argument("--fixture-dir", type=Path, default=HERE, help="Root of prepared cases and bucket output")
    parser.add_argument("--mixed-only", action="store_true", help="Report mixed duration grid without replacing fixed buckets")
    args = parser.parse_args()
    root = args.fixture_dir
    manifest = args.manifest or (root / "manifest.json")
    if not manifest.exists():
        manifest = root / "manifest-zh.json"
    # Use every fixture to report nominal d, then select speed variants without assumptions from token count.
    fixtures = {x["name"]: x for x in json.loads(manifest.read_text(encoding="utf-8"))}
    if args.mixed_only:
        fixtures = {name: x for name, x in fixtures.items() if x.get("english_callback")}
        if not fixtures:
            raise ValueError("Mixed fixtures have not been prepared")
    session = readonly_prefix(args.model, root)
    measured = []
    for name, fx in fixtures.items():
        base = root / "cases" / name / "onnx"
        inputs = {n: np.load(base / f"{n}.npy") for n in ("input_ids", "style")}
        for speed in SPEEDS:
            out, = session.run([DURATION], {**inputs, "speed": np.array([speed], dtype="<f4")})
            assert out.dtype == np.int64 and out.size == inputs["input_ids"].size and np.all(out >= 1), (name, out.shape)
            frames = out.flatten().tolist()
            d = int(sum(frames))
            measured.append({"name": name, "voice": fx["voice"], "speed": speed, "d": d, "frames": frames})
            if speed == 1:
                print(f"Nominal {name}: d={d}, D={next((c for c in BUCKETS if d <= c), 'smart split')}", flush=True)
    grid = "duration-grid-mixed.json" if args.mixed_only else "duration-grid.json"
    text_json(root / grid, {"path": str(args.model.resolve()), "ort": ort.__version__, "measurements": measured})
    if args.mixed_only:
        return
    chosen = {}
    low = 0
    used = set()
    for cap in BUCKETS:
        # Prefer female and different sentences to isolate natural-rate latency/quality.
        group = [m for m in measured if low < m["d"] <= cap]
        if not group:
            raise ValueError(f"No fixture in ({low},{cap}]")
        center = (low + cap) / 2
        key = lambda m: (m["voice"] != "zf_094", m["name"] in used, abs(math.log(m["speed"])),
                         abs(m["d"] - center), m["name"])
        pick = min(group, key=key)
        used.add(pick["name"])
        chosen[str(cap)] = prepare_chosen(fixtures[pick["name"]], cap, pick["speed"], pick["d"], pick["frames"], root)
        print(f"Bucket {cap}: {pick['name']} d={pick['d']} speed={pick['speed']}", flush=True)
        low = cap
    text_json(root / "bucket-manifest.json", chosen)


if __name__ == "__main__":
    main()
