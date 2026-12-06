"""Build an isolated, four-bucket NP7 candidate from a normalized Kokoro ONNX."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path, PurePosixPath
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CAPS = (32, 65, 128, 200)
MODEL_EXPR = 'onnx.load(ROOT/"models/kokoro-v1.0/onnx/model.onnx")'
ORIGINAL_BOUND = ('"/decoder/decoder/decode.3/Div_4_output_0", PREFIX+"Concat_3_output_0", '
                  '"/decoder/Slice_output_0"')


def dump(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def patch_once(source, old, new):
    if source.count(old) != 1:
        raise ValueError(f"Expected a single release-exporter anchor: {old}")
    return source.replace(old, new)


def load_release_tool(path, substitutions, **bindings):
    """Adapt inputs without editing or copying over any release builder/file."""
    code = path.read_text(encoding="utf-8")
    for old, new in substitutions:
        code = patch_once(code, old, new)
    sys.path.insert(0, str(path.parent))
    ns = dict(__file__=str(path), __name__="zh_np7_build", **bindings)
    exec(compile(code, str(path), "exec"), ns)
    return ns


def bucket_worker(args):
    abi = json.loads(args.abi.read_text(encoding="utf-8"))
    sys.argv = [__file__, "--scope", "bucket", "--sin", "fold", "--capacity",
                str(args.bucket), "--fixture", str(args.fixture)]
    if args.bucket == 200:
        sys.argv.append("--half-io")
    import onnx
    source = ROOT / "vocoder/build_late.py"
    export = load_release_tool(
        source, [(MODEL_EXPR, "ONNX_MODEL"), (ORIGINAL_BOUND, "*ZH_BOUND")],
        ZH_BOUND=abi["inputs"], ONNX_MODEL=onnx.load(args.model),
    )
    export.update(DEST=args.out, OUTPUT=abi["spectrum"])
    export["main"]()
    if args.bucket == 65:
        # The fused tail consumes inverse basis and envelope from THIS model.
        tail = ROOT / "waveopt/build.py"
        wave = load_release_tool(
            tail, [("onnx.load(ROOT/'models/kokoro-v1.0/onnx/model.onnx')", "ONNX_MODEL"),
                   ("['decoder.decoder.generator.stft.istft.stft.'+s for s in ('inverse_basis','window_sum')]",
                    "ZH_ISTFT")],
            ONNX_MODEL=export["ONNX_MODEL"], ZH_ISTFT=abi["istft"],
        )
        wave["build"](65, args.out / "bucket-fold/late.tflite", args.out / "wave65.tflite")


def compiler_command(distro, wsl_root, sdk_host, source, target):
    root = PurePosixPath(wsl_root)
    env = ["env", f"NEURON_SDK_HOST={sdk_host}"] if sdk_host else []
    return ["wsl", "-d", distro, "--", *env, "bash", str(root / "device/compile_dla.sh"),
            str(root / source), str(root / target), "--relax-fp32"]


def assets(args):
    import onnx
    sys.path[:0] = [str(ROOT / name) for name in ("hybrid", "cpuopt", "segmentation")]
    from guard_vocoder import guard
    from gate import duration_gate
    from rewrite import rewrite_parallel_stft
    abi = json.loads(args.abi.read_text(encoding="utf-8"))
    m = onnx.load(args.model)
    if [x.name for x in m.graph.output] != ["waveform"]:
        raise ValueError("Expected normalized CPU graph exposing only waveform")
    # Match the same duration-based segmentation and CPU frontend on both sides of A/B.
    cpu = onnx.ModelProto()
    cpu.CopyFrom(m)
    if abi["parallel_stft"]:
        rewrite_parallel_stft(cpu)
    onnx.save(duration_gate(cpu, duration=abi["duration"]), args.out / "cpu-smart.onnx")
    guard(m, args.out / "bucket-fold", bind_style=False, bucket_min=1, capacities=CAPS,
          named=True, pcm_caps=(65,), half_caps=(200,))
    if abi["parallel_stft"]:
        rewrite_parallel_stft(m)
    onnx.save(duration_gate(m, duration=abi["duration"]), args.out / "smart.onnx")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--abi", type=Path, required=True)
    p.add_argument("--fixture", type=Path, required=True, help="One real v1.1 utterance of d<=32")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--compile-jobs", type=int, default=2)
    p.add_argument("--wsl-distro", default="Ubuntu-22.04")
    p.add_argument("--wsl-root", default="/mnt/d/kokora", help="Linux path to this checkout")
    p.add_argument("--sdk-host", help="Linux path to neuron_sdk/host")
    p.add_argument("--bucket", type=int, choices=CAPS, help=argparse.SUPPRESS)
    args = p.parse_args()
    for field in ("model", "abi", "fixture", "out"):
        setattr(args, field, getattr(args, field).resolve())
    if not args.out.is_relative_to(HERE):
        p.error("Build must be within the v1.1 isolated experiment")
    if not args.wsl_root.startswith("/") or args.sdk_host and not args.sdk_host.startswith("/"):
        p.error("--wsl-root and --sdk-host must be absolute Linux paths")
    if args.compile_jobs < 1:
        p.error("--compile-jobs must be positive")
    if args.bucket:
        return bucket_worker(args)
    args.out.mkdir(parents=True, exist_ok=False)
    commands = {}

    def run(cmd, name):
        argv = list(map(str, cmd))
        with (args.out / f"{name}.log").open("wb") as f:
            subprocess.run(argv, check=True, stdout=f, stderr=subprocess.STDOUT, cwd=ROOT, timeout=900)

    for cap in CAPS:
        bname = {32: "bucket32-fold", 65: "bucket-fold", 128: "bucket128-fold", 200: "bucket200-fold-fp16io"}[cap]
        source = args.out / ("wave65.tflite" if cap == 65 else f"{bname}/late.tflite")
        commands[f"export-{cap}"] = [sys.executable, "-B", __file__, "--model", args.model,
                                    "--abi", args.abi, "--fixture", args.fixture, "--out",
                                    args.out, "--bucket", cap]
        archive = args.out / f"generator_{cap}.dla"
        commands[f"compile-{cap}"] = compiler_command(
            args.wsl_distro, args.wsl_root, args.sdk_host,
            source.relative_to(ROOT).as_posix(), archive.relative_to(ROOT).as_posix(),
        )
    dump(args.out / "commands.json", {k: list(map(str, v)) for k, v in commands.items()})
    with ThreadPoolExecutor(max_workers=args.compile_jobs) as executor:
        pending = []
        for cap in CAPS:
            run(commands[f"export-{cap}"], f"export-{cap}")
            pending.append(executor.submit(run, commands[f"compile-{cap}"], f"compile-{cap}"))
        assets(args)
        for compiled in pending:
            compiled.result()
    generated = [*args.out.glob("*.onnx"), *args.out.glob("*.dla"), *args.out.rglob("*.tflite")]
    manifest = {}
    for file in [args.model, args.abi, *generated]:
        with file.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        manifest[str(file.relative_to(HERE))] = dict(bytes=file.stat().st_size, sha256=digest)
    dump(args.out / "assets.json", manifest)


if __name__ == "__main__":
    main()
