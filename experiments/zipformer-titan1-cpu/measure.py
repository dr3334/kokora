"""Run Android CPU blocks. All measured times come from bench.cc on the device."""

import argparse
import json
import re
import shlex
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
FIXTURES = HERE / "fixtures"
MODEL = HERE.parents[1] / "models" / "zipformer-small-bilingual-zh-en-2023-02-16"
LIBS = HERE / "runtime" / "jniLibs" / "arm64-v8a"
REMOTE = "/data/local/tmp/kokora-zipformer-titan1-cpu"
SCORED_FILES = [line.split("\t", 1)[0] for line in (FIXTURES / "refs.tsv").read_text(encoding="utf-8").splitlines()]
MODELS = ["tokens.txt", "decoder-epoch-99-avg-1.onnx"] + [
    f"{part}-epoch-99-avg-1{suffix}.onnx"
    for part in ("encoder", "joiner") for suffix in ("", ".int8")
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--serial", required=True)
    ap.add_argument("--out", default="run-01")
    ap.add_argument("--action", choices=("prepare", "models", "smoke", "fast", "paced"), required=True)
    args = ap.parse_args()
    out = HERE / args.out
    if not re.fullmatch(r"[a-z0-9][a-z0-9-]*", args.out):
        ap.error("--out must be a simple run name")
    out.mkdir(exist_ok=True)

    def adb(*params, stdout=subprocess.PIPE, stderr=subprocess.PIPE):
        result = subprocess.run(["adb", "-s", args.serial, *map(str, params)],
                                stdout=stdout, stderr=stderr, check=False)
        if result.returncode:
            if result.stderr:
                print(result.stderr.decode("utf-8", errors="replace"))
            result.check_returncode()
        return result.stdout

    def shell(command, **kwargs):
        return adb("shell", command, **kwargs)

    def temperature():
        data = shell("dumpsys battery").decode()
        m = re.search(r"temperature:\s*(-?\d+)", data)
        return int(m[1]) / 10 if m else None

    def push(files, remote):
        adb("push", *files, remote)

    if args.action == "prepare":
        hardware = shell("getprop ro.product.model; getprop ro.board.platform; getprop ro.build.version.sdk; "
                         "getprop ro.product.cpu.abilist; getprop ro.build.fingerprint; "
                         "cat /sys/devices/system/cpu/cpufreq/policy7/cpuinfo_max_freq; "
                         "grep MemTotal /proc/meminfo; df -k /data/local/tmp").decode()
        (out / "device.txt").write_text(hardware, encoding="utf-8")
        if hardware.splitlines()[:4] != ["Titan 1", "mt6897", "36", "arm64-v8a"]:
            raise ValueError(f"Unexpected target: {hardware.splitlines()[:4]}")
        shell(f"mkdir -p {REMOTE}/lib {REMOTE}/wav {REMOTE}/model")
        push([HERE / "runtime" / "zipformer_bench"], f"{REMOTE}/")
        push([LIBS / x for x in ("libsherpa-onnx-c-api.so", "libonnxruntime.so")], f"{REMOTE}/lib/")
        push([FIXTURES / x for x in SCORED_FILES], f"{REMOTE}/wav/")
        (out / "fast.list").write_bytes("".join(f"wav/{x}\n" for x in SCORED_FILES).encode("ascii"))
        # One fixed item from each group, for the separate paced diagnostic.
        names = {}
        for line in (FIXTURES / "refs.tsv").read_text(encoding="utf-8").splitlines():
            name, split, _ = line.split("\t", 2)
            names.setdefault(split, name)
        (out / "paced.list").write_bytes("".join(f"wav/{x}\n" for x in names.values()).encode("ascii"))
        push([out / "fast.list", out / "paced.list"], f"{REMOTE}/")
        shell(f"chmod 700 {REMOTE}/zipformer_bench")
        print(hardware, flush=True)
        return

    if args.action == "models":
        paths = [MODEL / name for name in MODELS]
        size = sum(p.stat().st_size for p in paths)
        free = int(shell("df -k /data/local/tmp").decode().splitlines()[-1].split()[3]) * 1024
        if free < size + 100 * 1024**2:
            raise RuntimeError(f"Not enough free device space: {free} B (model {size} B)")
        push(paths, f"{REMOTE}/model/")
        for p in paths:
            seen = int(shell(f"stat -c %s {REMOTE}/model/{p.name}"))
            if seen != p.stat().st_size:
                raise RuntimeError(f"Size mismatch for {p.name}")
        smoke = MODEL / "test_wavs" / "0.wav"
        if smoke.is_file():
            push([smoke], f"{REMOTE}/wav/official-mixed.wav")
            entries = ["wav/official-mixed.wav"]
        else:
            entries = [f"wav/{SCORED_FILES[0]}"]
        (out / "smoke.list").write_bytes(("\n".join(entries) + "\n").encode("ascii"))
        push([out / "smoke.list"], f"{REMOTE}/")
        print(f"Model files verified on Android: {size} B", flush=True)
        return

    order = (["fp32", "int8"] if args.action == "smoke" else
             ["fp32", "int8", "int8", "fp32"] if args.action == "fast" else ["int8", "fp32"])
    for block, precision in enumerate(order, 1):
        base = out / f"{args.action}-{block:02}-{precision}"
        raw = base.with_suffix(".jsonl")
        status = base.with_suffix(".json")
        if status.exists() or raw.exists():
            raise FileExistsError(f"Choose a new output name; already exists: {base}")
        suffix = ".int8" if precision == "int8" else ""
        command = shlex.join([
            "./zipformer_bench", f"model/encoder-epoch-99-avg-1{suffix}.onnx",
            "model/decoder-epoch-99-avg-1.onnx", f"model/joiner-epoch-99-avg-1{suffix}.onnx",
            "model/tokens.txt", "1", f"{args.action}.list",
            "2" if args.action == "fast" else "1", "2" if args.action != "smoke" else "0",
            "paced" if args.action == "paced" else "fast",
        ])
        command = f"cd {REMOTE} && LD_LIBRARY_PATH=./lib taskset 80 {command}"
        before = temperature()
        print(f"{args.action} block {block}/{len(order)} {precision}: temperature {before} C", flush=True)
        try:
            with raw.open("xb") as stdout, base.with_suffix(".stderr.txt").open("xb") as stderr:
                shell(command, stdout=stdout, stderr=stderr)
        finally:
            status.write_text(json.dumps({"mode": args.action, "block": block, "precision": precision,
                                          "temperature_before_c": before, "temperature_after_c": temperature(),
                                          "command": command}, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
