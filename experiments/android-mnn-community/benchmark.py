"""Benchmark the exact ModelScope MNN artifact and the installed NPU path on Android."""
import argparse
import base64
import json
import math
import re
import shlex
import statistics
import subprocess
import struct
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
FIXTURES = PROJECT / "waveopt/inputs"
VOICE = PROJECT / "models/kokoro-v1.0/voices/af_heart.bin"
CASES = ("d26", "d65", "d92", "d146")
RUNTIME = "mnn_3.6.2_android_armv7_armv8_cpu_opencl_vulkan"
ORDER = ("smart", "mnn", "mnn", "smart")


def summarize(rows, wave):
    pcm = [sample for sample, in struct.iter_unpack("<f", wave.read_bytes())]
    if not pcm or not all(map(math.isfinite, pcm)) or not any(pcm):
        raise ValueError(f"Invalid waveform: {wave}")
    if any(r["samples"] != len(pcm) for r in rows):
        raise ValueError(f"Inconsistent waveform length: {wave}")
    times = [r["ms"] for r in rows]
    p50 = statistics.median(times)
    return {"p50_ms": p50, "p95_ms": statistics.quantiles(times, n=20, method="inclusive")[-1],
            "samples": len(pcm), "rtf": p50 * 24 / len(pcm), "n": len(times),
            "peak": max(map(abs, pcm)), "clipped": sum(abs(x) >= 1 for x in pcm)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--out", type=Path, default=HERE / "evidence")
    a = parser.parse_args()
    deploy = json.loads((PROJECT / "hybrid/build/deployment-smart.json").read_text(encoding="utf-8"))
    serial, smart = deploy["serial"], deploy["remote"]
    if deploy["mode"] != "smart" or not re.fullmatch(r"/data/local/tmp/kokora\.demo\.[A-Za-z0-9]+", smart):
        raise ValueError("Invalid existing smart deployment")
    adb = ["adb", "-s", serial]
    size = a.model.stat().st_size
    if size != 347727808:
        raise ValueError("Expected the pinned 347727808-byte community MNN artifact")
    build = HERE / "build"
    lib = build / "sdk" / RUNTIME / "arm64-v8a"
    files = (build / "mnn_kokoro", lib / "libMNN.so", lib / "libMNN_Express.so", lib / "libc++_shared.so", VOICE)
    if not all(file.is_file() for file in files):
        raise FileNotFoundError("Build the Android runner and libraries first")
    a.out.mkdir(parents=True, exist_ok=True)

    def run(*cmd, source=None):
        proc = subprocess.run([*adb, *map(str, cmd)], capture_output=True, text=True, encoding="utf-8",
                              errors="replace", stdin=source or subprocess.DEVNULL, timeout=240)
        if proc.returncode:
            raise RuntimeError(f"ADB command failed ({proc.returncode}): {proc.stdout}\n{proc.stderr}")
        return proc.stdout

    def shell(command, source=None):
        return run("shell", "-T", command, source=source)

    model, board, abi = shell("getprop ro.product.model; getprop ro.board.platform; getprop ro.product.cpu.abi").splitlines()
    if board != "mt6897" or abi != "arm64-v8a":
        raise RuntimeError(f"Unexpected Android test target: {model} {board} {abi}")
    shell(f"test -x {smart}/kokora && test -s {smart}/smart.onnx")
    remote = shell("mktemp -d /data/local/tmp/kokora.mnnbench.XXXXXX").strip()
    if not re.fullmatch(r"/data/local/tmp/kokora\.mnnbench\.[A-Za-z0-9]+", remote):
        raise RuntimeError(f"Unexpected scratch directory: {remote!r}")
    hot = {mode: [[] for _ in CASES] for mode in set(ORDER)}
    init = {mode: [] for mode in hot}
    try:
        for file in files:
            run("push", file, f"{remote}/{file.name}")
        shell(f"chmod 755 {remote}/mnn_kokoro")
        with tempfile.TemporaryDirectory() as td:
            for case in CASES:
                run("push", FIXTURES / case, f"{remote}/{case}")
            for mode in hot:
                jobs = Path(td) / f"{mode}.tsv"
                jobs.write_bytes("".join(f"{remote}/{c}\t{remote}/{mode}-{c}.f32\n" for c in CASES).encode())
                run("push", jobs, f"{remote}/{mode}.tsv")
        # Windows adb shell stdin is text-mode (a raw 0x1a ends the stream).
        # Use base64 only for transport; decode directly into the runner, not flash.
        with tempfile.TemporaryFile(dir=build) as transport:
            with a.model.open("rb") as weight:
                for chunk in iter(lambda: weight.read(3 * 1024 * 1024), b""):
                    transport.write(base64.b64encode(chunk))
            transport.flush()
            for number, mode in enumerate(ORDER):
                jobs = f"{remote}/{mode}.tsv"
                voice = f"{remote}/{VOICE.name}"
                if mode == "smart":
                    args = shlex.join(["taskset", "f0", "./kokora", "smart", f"@{jobs}", "-", "3", "2", "4"])
                    log = shell(f"cd {smart} && KOKORA_VOICE={voice} LD_LIBRARY_PATH=. {args}")
                else:
                    args = shlex.join(["taskset", "f0", "./mnn_kokoro", str(size), jobs, voice, "3", "2", "4"])
                    transport.seek(0)
                    log = shell(f"cd {remote} && base64 -d | LD_LIBRARY_PATH=. {args}", source=transport)
                (a.out / f"{number}-{mode}.jsonl").write_text(log, encoding="utf-8")
                rows = [json.loads(line) for line in log.splitlines() if line.startswith("{")]
                init[mode].extend(r["init_ms"] for r in rows if "init_ms" in r)
                for job, case in enumerate(CASES):
                    found = [r for r in rows if r.get("job") == job and r["iteration"] >= 0]
                    if len(found) != 3 or (mode == "smart" and any(r["npu_runs"] != 1 for r in found)):
                        raise RuntimeError(f"Invalid measurements for {mode}/{case}: {found}")
                    hot[mode][job].extend(found)
                    if number >= 2:
                        run("pull", f"{remote}/{mode}-{case}.f32", a.out / f"{mode}-{case}.f32")
                print(f"{number}: {mode}", flush=True)

        report = {"device": model, "platform": board, "abi": abi, "affinity": "f0",
                  "threads": 4, "order": ORDER, "warmups_per_block": 2, "init_ms": init, "cases": {}}
        for job, case in enumerate(CASES):
            row = {mode: summarize(hot[mode][job], a.out / f"{mode}-{case}.f32") for mode in hot}
            row["smart_vs_mnn_speedup"] = row["mnn"]["p50_ms"] / row["smart"]["p50_ms"]
            report["cases"][case] = row
        (a.out / "summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(report, indent=2), flush=True)
    finally:
        shell(f"rm -r -- {remote}")


if __name__ == "__main__":
    main()
