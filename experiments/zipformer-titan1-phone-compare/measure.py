"""Measure both existing Zipformer checkpoints using the installed Demo's Android JNI."""
import argparse
import json
from pathlib import Path, PurePosixPath
import re
import shlex
import subprocess
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "zipformer-titan1-alt"))
from run import Device, REMOTE

APK_PACKAGE = "com.example.qwenasrdemo"
DEMO_MODEL = "/data/local/tmp/mnn_models/sherpa-mnn-streaming-zipformer-bilingual-zh-en-2023-02-20"
CASES = ("demo-0220", "small-fp32", "small-w8")


def assets(stage, case):
    if case == "demo-0220":
        root = DEMO_MODEL
        suffix = "-epoch-99-avg-1.int8.mnn"
    elif case in CASES[1:]:
        root = f"{stage}/model/{case}"
        suffix = ".mnn"
    else:
        raise ValueError(case)
    return [*(f"{root}/{part}{suffix}" for part in ("encoder", "decoder", "joiner")), f"{root}/tokens.txt"]


def sample_run(device, stage, apk, out, case, label, smoke=False):
    stem = out / f"{case}-{label}"
    argv = ["taskset", "80", f"{stage}/recognize", *assets(stage, case),
            "smoke.list" if smoke else "fast.list", "1", "0" if smoke else "2"]
    cmd = f"cd {REMOTE} && DEMO_APK={shlex.quote(apk)} {shlex.join(argv)}"
    before = device.temp()
    stdout_path = stem.with_suffix(".stdout")
    with stdout_path.open("xb") as stdout, stem.with_suffix(".stderr").open("xb") as stderr:
        run = device.adb("shell", cmd, stdout=stdout, stderr=stderr)
    meta = {"case": case, "label": label, "command": cmd, "exit_code": run.returncode,
            "battery_before_c": before, "battery_after_c": device.temp()}
    stem.with_suffix(".json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    if run.returncode:
        print(stem.with_suffix(".stderr").read_text(encoding="utf-8", errors="replace"), file=sys.stderr)
        run.check_returncode()
    # The installed native library can flush diagnostic printf output after Java's JSONL.
    lines = stdout_path.read_text(encoding="utf-8").splitlines()
    jsonl = [line for line in lines if line.startswith("{")]
    rows = [json.loads(line) for line in jsonl]
    stem.with_suffix(".jsonl").write_text("\n".join(jsonl) + "\n", encoding="utf-8")
    wavs = [row for row in rows if row["kind"] == "wav"]
    if not rows or rows[0]["kind"] != "load" or rows[-1]["kind"] != "memory":
        raise ValueError(f"Incomplete output: {stem}")
    if not wavs or (not smoke and len(wavs) != 36) or any(row["steps"] < 1 for row in wavs):
        raise ValueError(f"Unexpected WAV data: {stem}")
    if smoke:
        for wav in wavs:
            print(f"{case} smoke: {wav['steps']} steps, {wav['text']}", flush=True)
    else:
        rtf = 16 * sum(w["ms"] for w in wavs) / sum(w["samples"] for w in wavs)
        print(f"{case}-{label}: RTF {rtf:.5f}, battery {before} C", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--serial", required=True)
    p.add_argument("--out", type=Path, default=HERE / "run-01")
    p.add_argument("--smoke-only", action="store_true")
    args = p.parse_args()
    d = Device(args.serial)
    info = d.verify()
    candidates = d.shell(f"pm path {APK_PACKAGE}").splitlines()
    apk = next((x.removeprefix("package:") for x in candidates if x.endswith("/base.apk")), "")
    if not re.fullmatch(r"/data/app/[-A-Za-z0-9_.~=/]+/base\.apk", apk) or ".." in PurePosixPath(apk).parts:
        raise ValueError(f"Unexpected Demo APK path: {apk}")
    if apk != (HERE / "input/apk-path.txt").read_text(encoding="utf-8").strip():
        raise ValueError("The Demo APK changed after the native libraries were captured")
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    (out / "device.txt").write_text("\n".join([*info, apk]) + "\n", encoding="utf-8")
    with d.package(HERE / "package", out, "phone-compare") as stage:
        paths = [p for case in CASES for p in assets(stage, case)]
        rows = d.shell("stat -c %s " + " ".join(shlex.quote(p) for p in paths)).splitlines()
        sizes = {case: sum(map(int, rows[i:i+4])) for i, case in zip(range(0, 12, 4), CASES)}
        (out / "model-bytes.json").write_text(json.dumps(sizes, indent=2) + "\n", encoding="utf-8")
        for case in CASES:
            sample_run(d, stage, apk, out, case, "smoke", True)
        if not args.smoke_only:
            for i, seq in enumerate((CASES, reversed(CASES)), start=1):
                for case in seq:
                    sample_run(d, stage, apk, out, case, f"{i:02}")


if __name__ == "__main__":
    main()
