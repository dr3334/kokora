"""Titan 1 exclusive lease required; stage only private temp and remove it at exit."""
import argparse
import datetime
import hashlib
import json
from pathlib import Path
import re
import shlex
import subprocess
import wave
import numpy as np
from host import H, ROOT, Q, MODELS, EVIDENCE, save, quality, qparams, BASIC
from package import STAGE, STATIC

BASE_DLA = ROOT / "vocoder/bucket-fold/late.dla"
STRICT_DLA = Q / "reciprocal-strict.dla"
LIB = ROOT / "hybrid/build/jni/arm64-v8a/libonnxruntime.so"
RUNNER = STAGE / "p8_runner"
DLA_RUN = ROOT / "device/bin/dla_run"
ORDER = [
    ["cpu", "float", "strict", "strict_recal", "mixed"],
    ["mixed", "strict_recal", "strict", "float", "cpu"],
    ["strict", "mixed", "cpu", "float", "strict_recal"],
    ["strict_recal", "float", "cpu", "mixed", "strict"],
]
SAFE = re.compile(r"/data/local/tmp/kokora\.p8\.[A-Za-z0-9]+")
KIT = {
    "cpu": ("cpu", None, None),
    "float": ("float", BASE_DLA, BASIC),
    "strict": ("strict", STRICT_DLA, Q / "reciprocal-strict.tflite"),
    "strict_recal": ("strict_recal", MODELS / "strict_recal.dla", MODELS / "strict_recal.tflite"),
}


def files(candidate):
    model = H / candidate["relative_model"]
    if not model.is_relative_to(MODELS):
        raise ValueError(model)
    return {**KIT, "mixed": ("float", model.with_suffix(".dla"), model)}


def checksum(path):
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    return {"path": path.relative_to(ROOT).as_posix(), "bytes": path.stat().st_size, "sha256": digest}


def preflight():
    selected = json.loads((EVIDENCE / "selected.json").read_text(encoding="utf-8"))
    k = files(selected)
    blobs = [LIB, RUNNER, DLA_RUN, STAGE / "weights.data"]
    for tag, (g, dla, tf) in k.items():
        blobs.append(STAGE / (g + ".onnx"))
        if dla and tf:
            blobs.extend((dla, tf))
    save(STATIC / "checksums.json", [checksum(b) for b in dict.fromkeys(blobs)])
    return selected, k


def rows(log):
    return [json.loads(s) for s in log.splitlines() if s.startswith("{")]


def write_audio(path, raw):
    a = np.fromfile(raw, "<f4")
    if not np.isfinite(a).all():
        raise ValueError(f"Nonfinite waveform {raw}")
    v = np.rint(a.astype(np.float64) * 32768)
    clamped = int(((v < -32768) | (v > 32767)).sum())
    pcm = v.clip(-32768, 32767).astype("<i2")
    raw.with_suffix(".pcm16").write_bytes(pcm.tobytes())
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(24000)
        w.writeframes(pcm.tobytes())
    return a, {
        "samples": a.size, "audio_seconds": a.size / 24000, "peak_fs": float(np.abs(a).max()),
        "rms_fs": float(np.sqrt(np.mean(a.astype(np.float64) ** 2))),
        "outside_unit_interval": int(((a < -1) | (a > 1)).sum()),
        "pcm16_clamped": clamped, "pcm16_fullscale_counts": int(((pcm == -32768) | (pcm == 32767)).sum()),
    }


def summarize(d, selected, k):
    cases = json.loads((STATIC / "device-cases.json").read_text(encoding="utf-8"))
    counts = {tag: [] for tag in k}
    timing = {tag: [] for tag in k}
    mem = {tag: [] for tag in k}
    for batch, tag in enumerate(t for v in ORDER for t in v):
        path = d / f"timing/{batch:02d}-{tag}.jsonl"
        rr = rows(path.read_text(encoding="utf-8"))
        batch_rows = [r for r in rr if r.get("iteration", -1) >= 0]
        if len(batch_rows) != 8:
            raise ValueError((path, "wrong timing count", len(batch_rows)))
        if not all(r["samples"] == cases[0]["samples"] and r["npu_runs"] == int(tag != "cpu") and
                   r["tokens"] == cases[0]["tokens"] for r in batch_rows):
            raise ValueError((path, "wrong route/fixture"))
        bounds = {
            "cpu": (0, 0), "float": (989652, 686488), "mixed": (989652, 686488),
            "strict": (247413, 171622), "strict_recal": (247413, 171622),
        }[tag]
        if any((r["input_bytes"], r["output_bytes"]) != bounds for r in batch_rows):
            raise ValueError((path, "wrong tensor byte count"))
        mem[tag].extend(r["memory"] for r in rr if "memory" in r)
        timing[tag].append({"batch": batch, "init": rr[0], "first_warmup": next(r for r in rr if "iteration" in r)})
        counts[tag].extend(batch_rows)
    output = {"selection": selected, "timing_fixture": cases[0], "gates": {}, "conditions": {}}
    for tag in k:
        perf = counts[tag]
        quality_rows = {}
        for r in cases:
            name = r["id"]
            raw = d / tag / (name + ".f32")
            y, peak = write_audio(raw.with_suffix(".wav"), raw)
            reference = np.fromfile(d / "cpu" / (name + ".f32"), "<f4")
            if y.shape != reference.shape or y.size != r["samples"]:
                raise ValueError((tag, name, "Invalid length"))
            quality_rows[name] = {**r, **peak, **quality(y, reference)}
        duration = cases[0]["samples"] / 24000
        def dist(vals):
            vals = [v for v in vals if v is not None]
            if not vals:
                return {"n": 0}
            return {"n": len(vals), "p50": float(np.percentile(vals, 50)), "p95": float(np.percentile(vals, 95)), "max": float(max(vals))}
        output["conditions"][tag] = {
            "hot_ms": dist([r["ms"] for r in perf]),
            "npu_sync_ms": dist([r["npu_ms"] for r in perf]),
            "rtf": dist([r["ms"] / 1000 / duration for r in perf]),
            "process_memory_kib": {v: dist([r.get(v) for r in mem[tag]]) for v in ("pss_kib", "vmhwm_kib", "rss_kib")},
            "memory_observations": mem[tag],
            "init_and_first_warmup": timing[tag],
            "logical_npu_input_bytes": sorted({r["input_bytes"] for r in perf}),
            "logical_npu_output_bytes": sorted({r["output_bytes"] for r in perf}),
            "quality_vs_same_phone_cpu": quality_rows,
            "archive_size_bytes": k[tag][1].stat().st_size if k[tag][1] else None,
        }
    base, cond = [output["conditions"][t] for t in ("float", "mixed")]
    gain = (1 - cond["hot_ms"]["p50"] / base["hot_ms"]["p50"]) * 100
    output["gates"] = {
        "mixed_six_snr_ge35_db": all(r["finite"] and r["snr_db"] >= 35
            for r in cond["quality_vs_same_phone_cpu"].values()),
        "mixed_zero_pcm16_clipping": all(v["pcm16_clamped"] == 0 for v in cond["quality_vs_same_phone_cpu"].values()),
        "mixed_no_more_raw_clipping_than_float": all(
            v["pcm16_clamped"] <= base["quality_vs_same_phone_cpu"][case]["pcm16_clamped"]
            for case, v in cond["quality_vs_same_phone_cpu"].items()),
        "mixed_gain_p50_pct": gain, "mixed_gain_ge5_pct": gain >= 5,
        "mixed_p95_no_regression": cond["hot_ms"]["p95"] <= base["hot_ms"]["p95"],
    }
    save(d / "summary.json", output)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--preflight-only", action="store_true")
    p.add_argument("--serial")
    p.add_argument("--run-id")
    p.add_argument("--summarize-only", type=Path)
    args = p.parse_args()
    if args.summarize_only:
        selected = json.loads((EVIDENCE / "selected.json").read_text(encoding="utf-8"))
        summarize(args.summarize_only, selected, files(selected))
        return
    selected, k = preflight()
    if args.preflight_only:
        print("Host preflight OK", selected["candidate"])
        return
    if not args.serial or not args.run_id or not re.fullmatch("[a-zA-Z0-9_-]{1,40}", args.run_id):
        p.error("Device lease is required. Pass --serial and private --run-id")
    d = H / "device" / args.run_id
    d.mkdir(parents=True, exist_ok=False)
    (d / "thermal").mkdir()
    (d / "timing").mkdir()
    manifest = json.loads((STATIC / "device-cases.json").read_text(encoding="utf-8"))
    def adb(*xs, timeout=240):
        cmd = ["adb", "-s", args.serial, *map(str, xs)]
        t = datetime.datetime.now(datetime.timezone.utc).isoformat()
        r = subprocess.run(cmd, capture_output=True, encoding="utf-8", errors="replace", timeout=timeout)
        with (d / "commands.jsonl").open("a", encoding="utf-8") as log:
            log.write(json.dumps({"at_utc": t, "argv": cmd, "exit": r.returncode, "stderr": r.stderr,
                                  "stdout": r.stdout}, ensure_ascii=False) + "\n")
        if r.returncode:
            raise RuntimeError(f"{cmd} returned {r.returncode}: {r.stderr} {r.stdout}")
        return r.stdout.strip()
    def shell(command):
        return adb("shell", command)
    device = shell("getprop ro.product.model; getprop ro.board.platform; getprop ro.build.version.sdk; getprop ro.build.fingerprint; uname -m; df -k /data")
    (d / "identity.txt").write_text(device + "\n", encoding="utf-8")
    if "titan" not in device.lower() or "mt6897" not in device.lower() or "aarch64" not in device.lower():
        raise ValueError(f"Target does not match Titan 1/MT6897/android arm64: {device}")
    remote = shell("mktemp -d /data/local/tmp/kokora.p8.XXXXXX")
    if not SAFE.fullmatch(remote):
        raise ValueError(remote)
    (d / "remote.txt").write_text(remote + "\n", encoding="utf-8")
    def record_thermal(name):
        temp = shell('dumpsys battery | grep -E "temperature|powered|status"; '
                     'for z in /sys/class/thermal/thermal_zone[0-9]*; do '
                     'if test -r "$z/type" && test -r "$z/temp"; then '
                     'echo "$(basename "$z") $(cat "$z/type") $(cat "$z/temp")"; fi; done; true')
        (d / f"thermal/{name}.log").write_text(temp + "\n", encoding="utf-8")
    try:
        shell(f"cd {remote} && touch p8-owned && mkdir {' '.join(k)}")
        for f in (LIB, RUNNER, DLA_RUN, STAGE / "weights.data"):
            adb("push", f, remote + "/")
        for name in ("inputs", "spectral"):
            adb("push", STAGE / name, remote + "/" + name)
        shell(f"cd {remote} && chmod 700 p8_runner dla_run")
        for tag, (g, dla, _) in k.items():
            (d / tag).mkdir()
            mode = "cpu" if tag == "cpu" else "bucket"
            adb("push", STAGE / (g + ".onnx"), f"{remote}/{tag}/{mode}.onnx")
            if dla:
                adb("push", dla, f"{remote}/{tag}/bucket.dla")
            shell(f"cd {remote}/{tag} && ln ../weights.data weights.data")
        print("P8 isolated staging complete", remote, flush=True)
        def run(tag, job, output, n, warm):
            mode = "cpu" if tag == "cpu" else "bucket"
            command = ["../p8_runner", mode, job, output, str(n), str(warm), "4"]
            return shell(f"cd {remote}/{tag} && LD_LIBRARY_PATH=.. KOKORA_TIMING=1 taskset f0 " + shlex.join(command))
        record_thermal("before")
        # Smoke each condition before spending the exclusive window on 160 hot samples.
        for tag in k:
            data = run(tag, "../inputs/test0", "smoke.f32", 1, 0)
            (d / tag / "smoke.jsonl").write_text(data + "\n", encoding="utf-8")
            job = next(r for r in rows(data) if r.get("iteration") == 0)
            if job["samples"] != manifest[0]["samples"] or job["npu_runs"] != int(tag != "cpu"):
                raise ValueError((tag, job))
        for batch, tag in enumerate(t for v in ORDER for t in v):
            record_thermal(f"{batch:02d}-{tag}-start")
            data = run(tag, "../inputs/test0", "timed.f32", 8, 2)
            (d / f"timing/{batch:02d}-{tag}.jsonl").write_text(data + "\n", encoding="utf-8")
            record_thermal(f"{batch:02d}-{tag}-end")
            print("timed", batch, tag, flush=True)
        for tag in k:
            jobs = d / tag / "jobs.tsv"
            jobs.write_bytes("".join(f"../inputs/{r['id']}\t{r['id']}.f32\n" for r in manifest).encode())
            adb("push", jobs, f"{remote}/{tag}/jobs.tsv")
            data = run(tag, "@jobs.tsv", "-", 1, 0)
            (d / tag / "quality.jsonl").write_text(data + "\n", encoding="utf-8")
            for r in manifest:
                cid = r["id"]
                adb("pull", f"{remote}/{tag}/{cid}.f32", d / tag / (cid + ".f32"))
            print("quality", tag, flush=True)
        for tag in ("strict", "strict_recal"):
            folder = d / tag / "spectral"
            folder.mkdir()
            ports = qparams(k[tag][2])
            for cid in ("test0", "test1"):
                inputs = " ".join(f"../spectral/{tag}/{cid}-{i}.i8" for i in range(4))
                data = shell(f"cd {remote}/{tag} && LD_LIBRARY_PATH=.. taskset f0 ../dla_run bucket.dla 0 1 {inputs} {cid}.i8")
                (folder / (cid + ".log")).write_text(data + "\n", encoding="utf-8")
                raw = folder / (cid + ".i8")
                adb("pull", f"{remote}/{tag}/{cid}.i8", raw)
                scales, zps = ports["outputs"][0]["scale"], ports["outputs"][0]["zero_point"]
                x = np.fromfile(raw, "i1")
                if x.size != 171622:
                    raise ValueError((raw, x.size))
                ((x.astype("<f4") - zps[0]) * scales[0]).tofile(raw.with_suffix(".f32"))
        record_thermal("after")
        summarize(d, selected, k)
    finally:
        if not SAFE.fullmatch(remote):
            raise ValueError(remote)
        shell(f"if [ -f {remote}/p8-owned ]; then rm -rf -- {remote}; fi; test ! -e {remote}")
        (d / "cleaned.txt").write_text(remote + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

