"""Reuse official v1.1 TFLite inputs; add D160 and compile for the two MT6897 MDLA cores."""
import argparse
import os
from pathlib import Path
import sys
import subprocess
import json

FAST = Path(__file__).resolve().parent
ZH = FAST.parent
sys.path.insert(0, str(ZH))
from build_np7 import ROOT, load_release_tool, MODEL_EXPR, ORIGINAL_BOUND

FLAGS = ["--relax-fp32", "--num-mdla=2", "--gno=SMP", "--l1-size-kb=3072",
         "--fast-planner", "--intval-color-fast"]


def export(cap, dest):
    import onnx
    abi = json.loads((ZH / "release-abi.json").read_text())
    source = ROOT / "vocoder/build_late.py"
    impl = load_release_tool(source, [(MODEL_EXPR, "MODEL"), (ORIGINAL_BOUND, "*BOUND")],
                             MODEL=onnx.load(ZH / "export/model.onnx"), BOUND=abi["inputs"])
    impl.update(DEST=dest, OUTPUT=abi["spectrum"])
    # An actual d=31 fixture exercises masking in every optional archive.
    sys.argv = [str(source), "--scope", "bucket", "--sin", "fold", "--capacity", str(cap),
                "--fixture", str(ZH / "fixtures/buckets/d32/onnx"), "--half-io"]
    impl["main"]()


def source_for(cap, out):
    raw = ZH / "np7-candidate"
    if cap == 65:
        return raw / "wave65.tflite"
    if cap in (32, 128):
        return raw / f"bucket{cap}-fold/late.tflite"
    folder = f"bucket{cap}-fold-fp16io"
    if cap == 200:
        return raw / folder / "late.tflite"
    src = out / folder / "late.tflite"
    if not src.exists():
        export(cap, out)
    return src


def compile_dla(src, dst, flags):
    distro = os.environ.get("KOKORA_WSL", "Ubuntu-22.04")
    wsl = ["wsl", "-d", distro, "--exec"]
    base = subprocess.check_output([*wsl,"wslpath","-a","-u",str(ROOT)],encoding="utf-8").strip()
    def linux(path):
        return base + "/" + path.resolve().relative_to(ROOT).as_posix()
    host = os.environ.get("KOKORA_NP_HOST")
    env = ["env", f"NEURON_SDK_HOST={host}"] if host else []
    cmd = [*wsl, *env, "bash", linux(ROOT/"device/compile_dla.sh"), linux(src), linux(dst), *flags]
    print(" ".join(cmd), flush=True)
    with dst.with_suffix(".log").open("wb") as log:
        subprocess.run(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=1000)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("caps", type=int, nargs="+")
    parser.add_argument("--out", type=Path, default=FAST/"build/smp")
    args = parser.parse_args()
    out = args.out.resolve()
    if not out.is_relative_to(FAST) or not all(1 <= c <= 200 for c in args.caps):
        parser.error("Use a directory inside fast and capacities 1..200")
    out.mkdir(parents=True, exist_ok=True)
    for cap in args.caps:
        dst = out / f"generator_{cap}.dla"
        if dst.exists():
            raise FileExistsError(dst)
        src = source_for(cap, out)
        # D200 O3 + L1 changed on the second request. Preserve the repeatable SMP plan.
        flags = [f for f in FLAGS if not f.startswith("--l1-")] if cap == 200 else FLAGS
        compile_dla(src, dst, flags)
        print(dst, dst.stat().st_size, flush=True)
        if cap == 160:
            guarded = out.parent / "safe" / dst.name
            guarded.parent.mkdir(exist_ok=True)
            if guarded.exists():
                raise FileExistsError(guarded)
            compile_dla(src, guarded, ["--relax-fp32"])
