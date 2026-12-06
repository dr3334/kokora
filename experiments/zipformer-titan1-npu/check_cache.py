"""In a native Android ORT process, close the model's real cache loop and compare all saved ports."""

import argparse
import json
import re
import subprocess
from pathlib import Path

import numpy as np
import onnx

HERE = Path(__file__).resolve().parent
REMOTE = "/data/local/tmp/kokora-zipformer-titan1-cpu"
MODEL = HERE.parents[1] / "models/zipformer-small-bilingual-zh-en-2023-02-16/encoder-epoch-99-avg-1.onnx"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--serial", required=True)
    p.add_argument("--candidate", required=True)
    args = p.parse_args()
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]*", args.candidate):
        p.error("invalid candidate basename")
    case = HERE / "cache" / "android-input"
    case.mkdir(exist_ok=True)
    out = HERE / "cache" / f"android-{args.candidate}"
    out.mkdir(exist_ok=False)
    source = onnx.load(str(MODEL), load_external_data=False)
    all_in = [v.name for v in source.graph.input]
    all_out = [v.name for v in source.graph.output]
    data = np.load(HERE / "cache/encoder-fp32.npz")
    features = data["in__" + all_in[0]]
    for n in range(len(features)):
        sub = case / str(n)
        sub.mkdir(exist_ok=True)
        for i, name in enumerate(all_in if n == 0 else all_in[:1]):
            data["in__" + name][n].tofile(sub / f"in-{i}.bin")

    def adb(*cmds):
        return subprocess.run(["adb", "-s", args.serial, *map(str, cmds)],
                              capture_output=True, check=True)
    base = f"npu/{args.candidate}"
    adb("shell", f"mkdir -p {REMOTE}/npu/cache-in {REMOTE}/{base}/cache-out")
    adb("push", HERE / "runtime/encoder_check", f"{REMOTE}/npu/")
    adb("shell", f"chmod 700 {REMOTE}/npu/encoder_check")
    adb("push", str(case) + "/.", f"{REMOTE}/npu/cache-in/")
    model = f"{base}/encoder-neuron.onnx"
    cmd = (f"cd {REMOTE} && LD_LIBRARY_PATH=./lib LD_PRELOAD=./npu/lib/libzipneuron.so "
           f"ZIP_ORT_ENCODER={model} ZIP_DLA_DIR={base} taskset 80 ./npu/encoder_check {model} "
           f"npu/cache-in {base}/cache-out {len(features)}")
    run = subprocess.run(["adb", "-s", args.serial, "shell", cmd], capture_output=True)
    (out / "stdout.log").write_bytes(run.stdout)
    (out / "stderr.log").write_bytes(run.stderr)
    if run.returncode:
        print(run.stderr.decode(errors="replace"))
        run.check_returncode()
    adb("pull", f"{REMOTE}/{base}/cache-out/.", out)
    metrics = {}
    for n in [0, 7, len(features) - 1]:
        row = {}
        for i, name in enumerate(all_out):
            ref = data["out__" + name][n]
            actual = np.fromfile(out / str(n) / f"out-{i}.bin", dtype=ref.dtype).reshape(ref.shape)
            err = np.asarray(actual, dtype=np.float64) - ref
            row[name] = {"dtype": str(ref.dtype), "shape": list(ref.shape),
                         "finite": bool(np.isfinite(actual).all()), "max_abs": float(np.abs(err).max()),
                         "rel_l2": float(np.linalg.norm(err) / max(1e-30, np.linalg.norm(ref)))}
        metrics[str(n)] = row
    result = {"closed_loop_chunks": len(features), "measured_chunk_outputs": metrics}
    (out / "summary.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print({n: {"encoder_out": row["encoder_out"], "length_caches_exact":
               all(v["max_abs"] == 0 for k, v in row.items() if "cached_len" in k)}
           for n, row in metrics.items()})
    if any(not value["finite"] or (value["dtype"] == "int64" and value["max_abs"] != 0)
           for row in metrics.values() for value in row.values()):
        raise ValueError("Output has nonfinite values or length-cache drift")


if __name__ == "__main__":
    main()
