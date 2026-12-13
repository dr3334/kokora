"""Paired P12 mmap/stream vs compact prefix + pipelined NP7. All clocks are on Android."""
import argparse
import json
from pathlib import Path
import re
import sys

import numpy as np
from stage import profile

FAST = Path(__file__).resolve().parent
sys.path.insert(0, str(FAST.parent))
from verify_np7 import Device, compare, dump, pcm16, quant, sound
from build_np7 import HERE as ZH

CASES = json.loads((ZH / "titan-cases.json").read_text(encoding="utf-8"))
VOICES = json.loads((FAST / "voices/cases.json").read_text(encoding="utf-8"))


def summarize(rows):
    summary = {}
    for arm in ("base", "fast"):
        arm_rows = [r for r in rows if r["arm"] == arm]
        cold = [r for r in arm_rows if not r["i"]]
        hot = [r for r in arm_rows if r["i"]]
        if not cold:
            continue
        summary[arm] = stats = {
            "cold_n": len(cold), "hot_n": len(hot), "peak_rss_kib": max(r["rss_kib"] for r in arm_rows),
            "temperature_c": [min(min(r["temp"]) for r in arm_rows), max(max(r["temp"]) for r in arm_rows)],
            "parts": [[p["frames"], p["archive"]] for p in cold[0]["parts"]],
        }
        for name in ("session_ms", "ready_ms", "main_first_ms", "main_last_ms"):
            stats[name] = quant([r[name] for r in cold])
        stats["first_dla_load_ms"] = quant([r["parts"][0]["load_ms"] for r in cold])
        if hot:
            for name in ("first_ms", "last_ms", "npu_ms"):
                stats[name] = quant([r[name] for r in hot])
            stats["rtf"] = quant([24*r["last_ms"]/r["samples"] for r in hot])
    if len(summary) == 2:
        a, b = summary["base"], summary["fast"]
        summary["speedup_p50"] = {k: a[k]["p50"]/b[k]["p50"] for k in a if isinstance(a[k], dict)}
    return summary


def reference(name, cpu_dir=ZH / "titan-zh-01"):
    if name in VOICES:
        path = FAST / "reference" / f"{name}-cpu.f32"
        idx = list(VOICES).index(name)
        row, = (r for r in map(json.loads, (path.parent / "cpu.jsonl").read_text().splitlines())
                if r.get("job") == idx)
    else:
        path = cpu_dir / f"{name}-cpu-0.f32"
        row = next(json.loads(s) for s in path.with_suffix(".log").read_text().splitlines() if '"job"' in s)
    return np.fromfile(path, "<f4"), [[x[k] for k in ("begin", "end", "frames")] for x in row["segments"]]


def check(row, cuts, arm):
    caps = [32, 65, 128, 160, 200] if arm == "fast" else [32, 65, 128, 200]
    parts = row["parts"]
    if cuts != [[x[k] for k in ("begin", "end", "frames")] for x in parts]:
        raise ValueError(f"CPU segmentation changed: {row}")
    for p in parts:
        cap = next(c for c in caps if c >= p["frames"])
        if p["archive"] != f"generator_{cap}.dla" or p["run_ms"] <= 0:
            raise ValueError(f"Wrong NPU archive: {row}")
    if row["samples"] != 600*sum(d for _, _, d in cuts):
        raise ValueError(f"Incomplete samples: {row}")


def run(d, name, arm, run_id, requests, *, folder, cpu_dir):
    model = "optimized.ort" if arm == "base" else "pipe"
    stem = f"{name}-{arm}"
    temp = "cat /sys/class/power_supply/battery/temp"
    out, _ = d.shell(f"cd {d.remote}/{folder} || exit 1; {temp}; "
                     f"LD_LIBRARY_PATH=.. taskset f0 ../stream {model} ../{name} {stem} {requests} "
                     f"|| exit 1; {temp}", name=f"{stem}-{run_id}")
    lines = out.strip().splitlines()
    temps = [int(lines[i])/10 for i in (0, -1)]
    rows = [json.loads(s) for s in lines if s.startswith("{")]
    if [r["i"] for r in rows] != list(range(requests)):
        raise ValueError(out)
    ref, cuts = reference(name, cpu_dir)
    for r in rows:
        check(r, cuts, arm)
        r.update(arm=arm, pair=run_id, temp=temps)
    # The native process compares every repeated FP32 and received PCM16.
    # Compare the first output across fresh processes too, not only within one loop.
    for suffix in ("f32", "pcm16"):
        path = d.out / f"{stem}.{suffix}"
        old = path.read_bytes() if path.exists() else None
        d.call("pull", f"{d.remote}/{folder}/{path.name}", path)
        if old is not None and old != path.read_bytes():
            raise ValueError(f"Cross-process drift: {stem}.{suffix}")
    y = np.fromfile(d.out / f"{stem}.f32", "<f4")
    if pcm16(y).tobytes() != (d.out / f"{stem}.pcm16").read_bytes():
        raise ValueError("Consumer PCM16 differs from generated audio")
    quality = compare(ref, y, [n for _, _, n in cuts])
    sound(d.out / f"{stem}.wav", y)
    return rows, quality


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage")
    p.add_argument("out", type=Path)
    p.add_argument("--pairs", type=int, default=6)
    p.add_argument("--requests", type=int, default=3)
    p.add_argument("--cpu-dir", type=Path, default=ZH / "titan-zh-01",
                   help="verify_np7.py output containing the five fixed CPU references")
    p.add_argument("--cases", nargs="+", choices=[*CASES, *VOICES], default=list(CASES))
    p.add_argument("--voices", action="store_true", help="Quality only, two requests per voice and length")
    p.add_argument("--all-smp", action="store_true", help="Reproduce rejected all-SMP experiment")
    args = p.parse_args()
    if not re.fullmatch(r"/data/local/tmp/zh11\.fast\.[a-zA-Z0-9]{6}", args.stage):
        p.error("Expected an isolated zh11.fast device directory")
    if args.pairs < 2 or args.pairs % 2 or args.requests < 2:
        p.error("Use even pairs >=2 and >=2 requests")
    args.out.mkdir(exist_ok=False, parents=True)
    d = Device(None, args.out)
    d.remote = args.stage
    identity = d.shell("getprop ro.product.model; getprop ro.board.platform; getprop ro.build.fingerprint; "
                       "ls -l /vendor/lib64/libneuron_runtime.7.so", name="device")[0]
    if identity.splitlines()[:2] != ["Titan 1", "mt6897"]:
        raise ValueError(identity)
    results = {}
    for name in (VOICES if args.voices else args.cases):
        rows, quality = [], {}
        case = VOICES[name] if name in VOICES else CASES[name]
        chosen = "fast" if args.all_smp else profile(case["voice"])
        for i in range(1 if args.voices else args.pairs):
            for arm in (["fast"] if args.voices else (["base", "fast"] if i%2==0 else ["fast", "base"])):
                rr, q = run(d, name, arm, i, 2 if args.voices else args.requests,
                            folder=chosen if arm == "fast" else "base", cpu_dir=args.cpu_dir)
                rows.extend(rr)
                quality[arm] = q
                print(name, i, arm, rr[0]["main_first_ms"], rr[-1]["last_ms"], q["passes"], flush=True)
        results[name] = dict(summary=summarize(rows), quality=quality, profile=chosen)
        dump(args.out / "results.json", results)
    if not all(q["passes"] for r in results.values() for q in r["quality"].values()):
        raise SystemExit("Some waveforms did not pass; inspect results.json")


if __name__ == "__main__":
    main()
