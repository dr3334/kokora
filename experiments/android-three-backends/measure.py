"""Collect first-output wall time and the missing Sherpa hot measurements on Titan_1."""
import argparse
import base64
import json
import re
import shlex
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
MNN = HERE.parent / "android-mnn-community"
sys.path.insert(0, str(MNN))
from benchmark import CASES, FIXTURES, RUNTIME, VOICE, summarize

BUILD = HERE / "build"
OUTPUT = HERE / "evidence"
SHERPA_LIB = BUILD / "sherpa-onnx-v2.0.3-android-aarch64-termux-shared/lib"
MNN_LIB = MNN / "build/sdk" / RUNTIME / "arm64-v8a"
WSL = Path(r"\\wsl.localhost\Ubuntu-22.04\home\dr\kokoro-backends\models")
SHERPA_MODEL = WSL / "sherpa-frontend-v1.0"
MODELS = {"mnn": WSL / "community-kokoro-v1.0-MNN/model.mnn",
          "sherpa": SHERPA_MODEL / "model.onnx"}


def json_lines(log):
    return [json.loads(line) for line in log.splitlines() if line.startswith("{")]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("engine", choices=("smart", "mnn", "sherpa"))
    parser.add_argument("--model", type=Path, help="Override the default WSL model file")
    parser.add_argument("--tokens", type=Path, default=SHERPA_MODEL / "tokens.txt")
    a = parser.parse_args()
    engine = a.engine
    model = a.model or MODELS.get(engine)
    deploy = json.loads((PROJECT / "hybrid/build/deployment-smart.json").read_text())
    smart = deploy["remote"]
    if deploy["mode"] != "smart" or not re.fullmatch(r"/data/local/tmp/kokora\.demo\.[A-Za-z0-9]+", smart):
        raise ValueError("Invalid smart deployment")
    adb = ["adb", "-s", deploy["serial"]]

    def run(*cmd, stdin=subprocess.DEVNULL):
        p = subprocess.run([*adb, *map(str, cmd)], stdin=stdin, capture_output=True,
                           text=True, encoding="utf-8", errors="replace", timeout=360)
        if p.returncode:
            raise RuntimeError(f"ADB exit {p.returncode}: {p.stdout}\n{p.stderr}")
        return p.stdout + p.stderr

    def shell(cmd, stdin=subprocess.DEVNULL):
        return run("shell", "-T", cmd, stdin=stdin)

    if shell("getprop ro.board.platform").strip() != "mt6897":
        raise RuntimeError("Expected the existing Titan_1 MT6897 target")
    OUTPUT.mkdir(exist_ok=True)
    remote = shell("mktemp -d /data/local/tmp/kokora.threebench.XXXXXX").strip()
    if not re.fullmatch(r"/data/local/tmp/kokora\.threebench\.[A-Za-z0-9]+", remote):
        raise RuntimeError("Invalid scratch directory")
    cold = {case: [] for case in CASES}
    voice = f"{remote}/{VOICE.name}"
    try:
        run("push", VOICE, voice)
        if engine != "sherpa":
            for case in CASES:
                run("push", FIXTURES / case, f"{remote}/{case}")
        if engine == "smart":
            logs = []
            for repeat in range(3):
                for case in CASES:
                    args = shlex.join(["taskset", "f0", "./kokora", "smart", f"{remote}/{case}",
                                       f"{remote}/cold.f32", "1", "0", "4"])
                    log = shell(f"cd {smart} && {{ time -p env KOKORA_VOICE={voice} LD_LIBRARY_PATH=. {args}; }} 2>&1")
                    found = re.search(r"^real\s+([\d.]+)", log, flags=re.MULTILINE)
                    rows = json_lines(log)
                    if (not found or len(rows) != 2 or rows[1]["npu_runs"] != 1
                            or rows[1]["samples"] != int(case[1:]) * 600):
                        raise RuntimeError(f"Missing smart wall measurement: {log}")
                    cold[case].append(1000 * float(found[1]))
                    logs.append({"case": case, "repeat": repeat, "wall_ms": cold[case][-1],
                                 "model": rows[0], "inference": rows[1]})
                print(f"smart cold repeat {repeat + 1}", flush=True)
            (OUTPUT / "smart-cold.jsonl").write_text(
                "".join(json.dumps(x) + "\n" for x in logs), encoding="utf-8")
        else:
            if engine == "mnn":
                binaries = (MNN / "build/mnn_kokoro", MNN_LIB / "libMNN.so",
                            MNN_LIB / "libMNN_Express.so", MNN_LIB / "libc++_shared.so")
                jobs = (CASES * 3)
                manifest = "".join(f"{remote}/{c}\t{remote}/cold.f32\n" for c in jobs)
            else:
                binaries = (BUILD / "sherpa_kokoro", SHERPA_LIB / "libsherpa-onnx-c-api.so",
                            SHERPA_LIB / "libonnxruntime.so", BUILD / "libc++_shared.so")
                run("push", a.tokens, f"{remote}/tokens.txt")
                v = json.loads((PROJECT / "models/kokoro-v1.0/tokenizer.json").read_text(encoding="utf-8"))["model"]["vocab"]
                symbols = {i: k for k, i in v.items()}
                jobs = CASES
                manifest = ""
                for case in jobs:
                    folder = FIXTURES / case
                    ipa = "".join(symbols[i] for i, in struct.iter_unpack("<q", (folder / "input_ids.bin").read_bytes()))
                    speed, = struct.unpack("<f", (folder / "speed.bin").read_bytes())
                    manifest += f"{speed}\t{ipa}\t{remote}/{case}.f32\n"
            for binary in binaries:
                run("push", binary, f"{remote}/{binary.name}")
            shell(f"chmod +x {remote}/{binaries[0].name}")
            with tempfile.TemporaryDirectory() as td:
                path = Path(td) / "jobs.tsv"
                path.write_bytes(manifest.encode("utf-8"))
                run("push", path, f"{remote}/jobs.tsv")
            size = model.stat().st_size
            expected = {"mnn": 347727808, "sherpa": 325532374}
            if size != expected[engine]:
                raise ValueError(f"Unexpected model file size: {size}, wanted {expected[engine]}")
            args = ["taskset", "f0", f"./{binaries[0].name}", str(size), "jobs.tsv", voice]
            args += ["1", "0", "4"] if engine == "mnn" else ["tokens.txt", "4"]
            with tempfile.TemporaryFile(dir=BUILD) as transport, model.open("rb") as source:
                for data in iter(lambda: source.read(3 * 1024 * 1024), b""):
                    transport.write(base64.b64encode(data))
                transport.seek(0)
                print(f"{engine}: streaming model to Android RAM", flush=True)
                log = shell(f"cd {remote} && base64 -d | LD_LIBRARY_PATH=. {shlex.join(args)}",
                            stdin=transport)
            (OUTPUT / f"{engine}.jsonl").write_text(log, encoding="utf-8")
            rows = json_lines(log)
            for row in rows:
                if "wall_ms" in row:
                    case = jobs[row["job"]]
                    if row["samples"] != int(case[1:]) * 600:
                        raise RuntimeError(f"Unexpected cold output length for {engine}/{case}: {row}")
                    cold[case].append(row["wall_ms"])
            if engine == "sherpa":
                hot = {}
                for i, case in enumerate(jobs):
                    samples = [r for r in rows if r["job"] == i and "wall_ms" not in r and r["iteration"] >= 0]
                    if len(samples) != 6:
                        raise RuntimeError(f"Wrong number of hot runs for {case}: {len(samples)}")
                    wave = OUTPUT / f"sherpa-{case}.f32"
                    run("pull", f"{remote}/{case}.f32", wave)
                    hot[case] = summarize(samples, wave)
                (OUTPUT / "sherpa-hot.json").write_text(json.dumps(hot, indent=2) + "\n", encoding="utf-8")
        if any(len(samples) != 3 for samples in cold.values()):
            raise RuntimeError(f"Expected 3 cold measurements per case: {cold}")
        (OUTPUT / f"{engine}-wall.json").write_text(json.dumps(cold, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(cold, indent=2), flush=True)
    finally:
        shell(f"rm -r -- {remote}")


if __name__ == "__main__":
    main()
