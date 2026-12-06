"""Run pinned Android baselines and an encoder DLA candidate without changing recognizer settings."""

import argparse
import json
import re
import shlex
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
REMOTE = "/data/local/tmp/kokora-zipformer-titan1-cpu"
CANDIDATE_FILE = "encoder-neuron.onnx"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--serial", required=True)
    ap.add_argument("--candidate", required=True)
    ap.add_argument("--action", choices=("deploy", "smoke", "matrix", "candidate"), required=True)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--cpu-joiner-int8", action="store_true",
                    help="separate ablation: keep the joiner on CPU but load its INT8 graph for the NPU variant")
    args = ap.parse_args()
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]*", args.candidate):
        ap.error("candidate must be a directory basename")
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    candidate = HERE / "conversion" / args.candidate
    remote_bin = f"npu/{args.candidate}"

    def adb(*params):
        return subprocess.run(["adb", "-s", args.serial, *map(str, params)],
                              capture_output=True, check=True).stdout

    def shell(command):
        return adb("shell", command).decode("utf-8")

    def temperature():
        match = re.search(r"temperature:\s*(-?\d+)", shell("dumpsys battery"))
        return int(match[1]) / 10 if match else None

    hardware = shell("getprop ro.product.model; getprop ro.board.platform; getprop ro.build.version.sdk; "
                     "getprop ro.product.cpu.abilist; taskset 80 grep Cpus_allowed_list /proc/self/status")
    lines = hardware.splitlines()
    if lines[:4] != ["Titan 1", "mt6897", "36", "arm64-v8a"] or lines[-1].split()[-1] != "7":
        raise RuntimeError(f"Unexpected Android target or CPU affinity:\n{hardware}")
    (out / "device.txt").write_text(hardware, encoding="utf-8")

    if args.action == "deploy":
        archives = sorted(candidate.glob("*.dla"))
        paths = [candidate / CANDIDATE_FILE, *archives]
        if not archives or not paths[0].is_file():
            raise FileNotFoundError(f"Expected encoder-neuron.onnx and DLA files in {candidate}")
        artwork = {p.name: p.stat().st_size for p in paths}
        free = int(shell("df -k /data/local/tmp").splitlines()[-1].split()[3]) * 1024
        if sum(artwork.values()) + 80 * 1024**2 > free:
            raise RuntimeError(f"Need room to preserve 80 MiB reserve. Free={free}, candidate={artwork}")
        shell(f"mkdir -p {REMOTE}/{remote_bin} {REMOTE}/npu/lib")
        adb("push", HERE / "runtime/libzipneuron.so", f"{REMOTE}/npu/lib/")
        adb("push", *paths, f"{REMOTE}/{remote_bin}/")
        check = {p.name: int(shell(f"stat -c %s {REMOTE}/{remote_bin}/{p.name}")) for p in paths}
        if check != artwork:
            raise ValueError(f"File mismatch: {check}, expected {artwork}")
        (out / "deployment.json").write_text(json.dumps({"archives": artwork, "free_before_bytes": free},
                                                        indent=2) + "\n", encoding="utf-8")
        print("Deployed", args.candidate, artwork)
        return
    order = {"smoke": ("npu",), "matrix": ("fp32", "int8", "npu", "npu", "int8", "fp32"),
             "candidate": ("npu", "npu")}[args.action]
    for block, backend in enumerate(order, 1):
        suffix = ".int8" if backend == "int8" else ""
        joiner_suffix = ".int8" if backend == "npu" and args.cpu_joiner_int8 else suffix
        encoder = (f"{remote_bin}/{CANDIDATE_FILE}" if backend == "npu" else
                   f"model/encoder-epoch-99-avg-1{suffix}.onnx")
        smoke = args.action == "smoke"
        cmd = shlex.join([
            "taskset", "80", "./zipformer_bench", encoder, "model/decoder-epoch-99-avg-1.onnx",
            f"model/joiner-epoch-99-avg-1{joiner_suffix}.onnx", "model/tokens.txt", "1",
            "smoke.list" if smoke else "fast.list", "1" if smoke else "2", "0" if smoke else "2", "fast",
        ])
        env = f"LD_LIBRARY_PATH=./lib LD_PRELOAD=./npu/lib/libzipneuron.so ZIP_ORT_ENCODER={encoder}"
        if backend == "npu":
            env += f" ZIP_DLA_DIR={remote_bin}"
        cmd = f"cd {REMOTE} && {env} {cmd}"
        key = out / f"{args.action}-{block:02}-{backend}"
        stdout, stderr = key.with_suffix(".jsonl"), key.with_suffix(".stderr")
        if stdout.exists() or stderr.exists():
            raise FileExistsError(f"Already measured: {key}")
        before = temperature()
        print(f"{block}/{len(order)} {backend}, battery {before} C", flush=True)
        with stdout.open("xb") as f, stderr.open("xb") as e:
            ret = subprocess.run(["adb", "-s", args.serial, "shell", cmd], stdout=f, stderr=e)
        key.with_suffix(".json").write_text(
            json.dumps({"candidate": args.candidate, "backend": backend, "command": cmd, "exit": ret.returncode,
                        "joiner": "int8" if joiner_suffix else "fp32",
                        "battery_before_c": before, "battery_after_c": temperature()}, indent=2) + "\n", encoding="utf-8",
        )
        if ret.returncode:
            print(stderr.read_text(encoding="utf-8", errors="replace"))
            ret.check_returncode()
        records = [json.loads(x[10:]) for x in stderr.read_text(encoding="utf-8").splitlines()
                   if x.startswith("ZIP_TRACE ")]
        if not all(any(r.get("stage") == n and r["calls"] > 0 for r in records)
                   for n in ("encoder", "decoder", "joiner")):
            raise ValueError(f"Trace failed to see valid recognizer calls in {stderr}")
        if (backend == "npu") != any(r.get("archive") and r["calls"] > 0 for r in records):
            raise ValueError(f"NPU calls did not match the selected backend in {stderr}")


if __name__ == "__main__":
    main()
