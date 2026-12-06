"""Export an additional isolated P9 bucket, preserving default model and routing."""
import argparse
from pathlib import Path
import shlex
import subprocess
import sys

from bench import checksum, write_json

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PAIRS = {48: (33, "pcm"), 96: (66, "spectrum"), 160: (129, "fp16")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cap", type=int, choices=PAIRS)
    parser.add_argument("baseline", type=Path, help="Saved P9 baseline evidence")
    parser.add_argument("output", type=Path, help="New candidate directory under P9")
    args = parser.parse_args()
    out = args.output.resolve()
    if not out.is_relative_to(HERE):
        parser.error("Output must be inside the isolated P9 directory")
    if not (args.baseline / "summary.json").is_file():
        parser.error("Measure boundaries before choosing a candidate")
    case, layout = PAIRS[args.cap]
    fixture = (args.baseline / "inputs" / f"cpu{case}").resolve(strict=True)
    out.mkdir(parents=True)
    cap = args.cap
    half = layout == "fp16"
    exporter = ROOT / "vocoder"
    code = (
        "from pathlib import Path; import sys; "
        "sys.path.insert(0, sys.argv.pop(1)); import build_late; "
        "build_late.DEST = Path(sys.argv.pop(1)); build_late.main()"
    )
    parent = out / f"bucket{cap}-fold{'-fp16io' if half else ''}"
    commands = []

    def run(command, log):
        cmd = [str(item) for item in command]
        commands.append(shlex.join(cmd))
        (out / "commands.txt").write_text("\n".join(commands) + "\n", encoding="utf-8")
        with (out / log).open("wb") as stream:
            subprocess.run(cmd, stdout=stream, stderr=subprocess.STDOUT, check=True, cwd=ROOT, timeout=420)

    run([sys.executable, "-B", "-c", code, exporter, out, "--scope", "bucket", "--sin", "fold",
         "--capacity", cap, "--fixture", fixture, *(["--half-io"] if half else [])], "export.log")
    tflite = parent / "late.tflite"
    if layout == "pcm":
        src = tflite
        tflite = out / "wave.tflite"
        run([sys.executable, "-B", ROOT / "waveopt/build.py", cap, src, tflite], "pcm-tail.log")
    dra = out / f"generator_{cap}.dla"
    linux_root = Path("/mnt/d/kokora")
    linux = lambda p: "/mnt/d/kokora/" + p.relative_to(ROOT).as_posix()
    run(["wsl", "-d", "Ubuntu-22.04", "--", "bash", linux_root.joinpath("device/compile_dla.sh").as_posix(),
         linux(tflite), linux(dra), "--relax-fp32"], "compile.log")
    sys.path[:0] = [str(ROOT / n) for n in ["hybrid", "cpuopt", "segmentation"]]
    import onnx
    from guard_vocoder import guard
    from gate import duration_gate
    from rewrite import rewrite_parallel_stft
    model = guard(onnx.load(ROOT / "models/kokoro-v1.0/onnx/model.onnx"),
                  ROOT / "vocoder/bucket-fold", bind_style=False, bucket_min=1,
                  capacities=sorted([32, 65, 128, 200, cap]), named=True,
                  half_caps=(160, 200) if half else (200,),
                  pcm_caps=(48, 65) if layout == "pcm" else (65,))
    rewrite_parallel_stft(model)
    result = duration_gate(model)
    onnx.save(result, out / "smart.onnx")
    assets = [out / "smart.onnx", dra, *out.rglob("*.tflite")]
    write_json(out / "checksums.json", {file.relative_to(out).as_posix(): checksum(file) for file in assets})
    print(f"P9 D{cap} {layout} DLA: {dra.stat().st_size} bytes; smart.onnx built in {out}")


if __name__ == "__main__":
    main()
