"""Interleaved Titan 1 CLI benchmark for two isolated, already-pushed deployments."""
import argparse
import json
import re
import shlex
import subprocess
from pathlib import Path

import numpy as np


def adb(*args):
    proc = subprocess.run(["adb", *map(str, args)], text=True, encoding="utf-8", stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT, check=True)
    return proc.stdout


def sample(values):
    if not values:
        return None
    return dict(n=len(values), p50=round(float(np.median(values)), 3), p95=round(float(np.percentile(values, 95)), 3))


def compare(a, b):
    x, y = [np.fromfile(p, "<f4").astype(np.float64) for p in (a, b)]
    if not x.size or not y.size or not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError(f"Invalid output: {a}, {b}")
    return {"samples": [x.size, y.size], "clipped": [int(np.count_nonzero(np.abs(v) > 1)) for v in (x, y)],
            "exact": np.array_equal(x, y), "snr_db": (
                None if x.size != y.size or np.array_equal(x, y) else float(20*np.log10(np.linalg.norm(x)/np.linalg.norm(x-y))))}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dest", type=Path)
    p.add_argument("--a", required=True, help="absolute device directory:executable")
    p.add_argument("--b", required=True)
    p.add_argument("--fixtures", required=True, help="device root containing inputs and af_heart.bin")
    p.add_argument("--cases", nargs="+", default=["d26", "d65"])
    p.add_argument("--mode", choices=["smart", "bucket"], default="smart")
    p.add_argument("--cold", type=int, default=0, help="even sample count per variant and case")
    p.add_argument("--hot", type=int, default=30, help="even sample count per variant and case")
    p.add_argument("--timing", action="store_true")
    a = p.parse_args()
    if a.cold < 0 or a.hot < 0 or a.cold % 2 or a.hot % 2 or not (a.cold or a.hot):
        p.error("sample counts must be nonnegative and even, with at least one nonzero")
    a.dest.mkdir(parents=True, exist_ok=False)
    variants = dict(a=a.a.split(":"), b=a.b.split(":"))
    summary = {}
    for case in a.cases:
        detail = {"cold":{"a":[], "b":[]}, "hot":{"a":[], "b":[]}}
        with (a.dest/f"{case}.jsonl").open("w", encoding="utf-8") as log:
            for phase, n in (("cold", a.cold), ("hot", a.hot)):
                if not n:
                    continue
                for variant in "abba"*(n//2 if phase=="cold" else 1):
                    path, exe = variants[variant]
                    out = f"{path}/bench-{variant}-{case}.f32"
                    cmd = shlex.join(["taskset", "f0", f"./{exe}", a.mode, f"{a.fixtures}/{case}", out,
                                      str(1 if phase=="cold" else n//2), "0" if phase=="cold" else "2", "4"])
                    profile = "KOKORA_TIMING=1 " if a.timing else ""
                    voice = shlex.quote(f"{a.fixtures}/af_heart.bin")
                    raw = adb("shell", f"cd {shlex.quote(path)} && {profile}KOKORA_VOICE={voice} LD_LIBRARY_PATH=. time -p {cmd}")
                    events = [json.loads(s) for s in raw.splitlines() if s.startswith("{")]
                    init, *rows = events
                    if not rows or len(rows) != (1 if phase=="cold" else n//2+2):
                        raise ValueError(raw)
                    wall = float(re.search(r"(?m)^real\s+([0-9.]+)", raw)[1])*1000
                    for rec in rows:
                        rec.update(init_ms=init["init_ms"], process_wall_ms=wall, env_ms=init.get("env_ms"))
                        log.write(json.dumps(dict(variant=variant, phase=phase, **rec))+"\n")
                        if rec["iteration"]>=0:
                            detail[phase][variant].append(rec)
                    log.flush()
        result = {}
        for phase in (k for k, n in (("cold", a.cold), ("hot", a.hot)) if n):
            result[phase] = {}
            for variant, rows in detail[phase].items():
                keys = ["ms", "npu_ms", "init_ms", "process_wall_ms"] if phase=="cold" else ["ms", "npu_ms"]
                keys += ["env_ms", "main_to_pcm_ms", "pcm_ready_ms", "input_read_ms", "voice_read_ms", "write_ms"] if phase=="cold" else []
                row = {k: sample([r[k] for r in rows if r.get(k) is not None]) for k in keys}
                row.update(npu_runs=sorted({r["npu_runs"] for r in rows}),
                           input_bytes=sorted({r["input_bytes"] for r in rows}),
                           output_bytes=sorted({r["output_bytes"] for r in rows}))
                for k in ("library_ms", "create_ms", "ports_ms", "input_bind_ms", "transfer_prep_ms"):
                    values=[sum(e.get(k,0) for e in r["neuron"]) for r in rows if "neuron" in r]
                    if values:
                        row[k]=sample(values)
                result[phase][variant]=row
        for variant, (path, _) in variants.items():
            adb("pull", f"{path}/bench-{variant}-{case}.f32", a.dest/f"{case}-{variant}.f32")
        result["audio"]=compare(a.dest/f"{case}-a.f32", a.dest/f"{case}-b.f32")
        summary[case]=result
        (a.dest/"summary.json").write_text(json.dumps(summary, indent=2)+"\n", encoding="utf-8")
        print(case, json.dumps(result), flush=True)


if __name__ == "__main__":
    main()

