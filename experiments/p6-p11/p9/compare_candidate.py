"""Measure one new isolated P9 DLA: same input, same ABI family, 30 paired device observations."""
import argparse
import json
from pathlib import Path
import re
import shlex
from shutil import copyfile

from bench import BASE, Device, HERE, ROOT, checksum, infer, quality, span, summary, write_json
from build_candidate import PAIRS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cap", type=int, choices=PAIRS)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--base", default=BASE)
    parser.add_argument("--serial")
    a = parser.parse_args()
    out = a.output.resolve()
    cad = a.candidate.resolve(strict=True)
    base = a.baseline.resolve(strict=True)
    assert all(p.is_relative_to(HERE) for p in (out, cad, base))
    out.mkdir(parents=True)
    case = PAIRS[a.cap][0]
    larger = {48: 65, 96: 128, 160: 200}[a.cap]
    dev = Device(out, a.base, a.serial)
    try:
        dev.setup()
        dev.push(cad / "smart.onnx", "smart.onnx")
        arch = f"generator_{a.cap}.dla"
        dev.push(cad / arch, arch)
        export = dev.common(None, "smart", False).replace(" env ", " env KOKORA_EXPORT_ORT=./candidate-optimized.onnx ", 1)
        export += " " + shlex.join([dev.path(case), "export.f32", "1", "0", "4"])
        smoke = dev.collect(export, out / "export-device.log")
        assert smoke[-1]["npu_runs"] == 1
        dev.pull(dev.remote + "/candidate-optimized.onnx", cad / "candidate-optimized.onnx")
        model_files = {"baseline": "./smart-verified.onnx", "candidate": "./candidate-optimized.onnx"}
        jobs = out / "cold-warm.tsv"
        jobs.write_bytes("".join(f"{p}\tq-{i}.f32\n" for i, p in enumerate(
            [dev.path(32), dev.path(case), dev.path(case), dev.path(case)])).encode("utf-8"))
        dev.push(jobs, "cold-warm.tsv")
        state = {k: {"first": [], "warm": [], "runs": []} for k in model_files}
        for i in range(30):
            order = ("baseline", "candidate") if i % 2 == 0 else ("candidate", "baseline")
            for variant in order:
                stats = state[variant]
                name = f"{variant}-{i:02d}.log"
                path = out / name
                before = dev.temperatures()
                all_rows = dev.collect(dev.common(model_files[variant], "smart") + " @cold-warm.tsv - 1 0 4", path)
                after = dev.temperatures()
                first, _, warm = infer([row for row in all_rows if row.get("job", -1) >= 1], case)
                init, cap = all_rows[0], a.cap if variant == "candidate" else larger
                assert all(row["neuron"][0]["archive"] == f"generator_{cap}.dla" for row in (first, warm))
                assert first["neuron"][0]["model_created"] and not warm["neuron"][0]["model_created"], all_rows
                stats["first"].append(first)
                stats["warm"].append(warm)
                stats["runs"].append({"before_degC": before, "after_degC": after,
                                      "peak_rss_KiB": dev.peak(path), "init_ms": init["init_ms"], "log": name})
                if i == 29:
                    dev.pull(dev.remote + "/q-3.f32", out / f"{variant}.f32")
            print(f"P9 D{a.cap} vs D{larger}, d={case}, paired sample {i+1}/30", flush=True)
        result = {}
        for variant, keys in state.items():
            first, warm, runs = keys["first"], keys["warm"], keys["runs"]
            phases = {k: span([row["neuron"][0][k] for row in first])
                      for k in ["create_ms", "ports_ms", "library_ms"]}
            stats = summary(warm, runs)
            stats.update(archive_cold_ms=span([r["ms"] for r in first]),
                         archive_cold_sync_ms=span([n["npu_ms"] for n in first]),
                         paired_cold_minus_warm_ms=span([x["ms"] - y["ms"] for x, y in zip(first, warm, strict=True)]),
                         archive_cold_lifecycle_ms=phases,
                         vs_cpu=quality(out / f"{variant}.f32", base / f"cpu-d{case}.f32"),
                         vs_verified_P0=quality(out / f"{variant}.f32", base / f"p0-d{case}.f32"))
            result[variant] = stats
        checks = {}
        for sample in (65, 128, 200, 201):
            if sample == case:
                continue
            audio = out / f"regression-d{sample}.f32"
            rows, _ = dev.once(model_files["candidate"], sample, 1, 0, f"regression-d{sample}", audio)
            ver = quality(audio, base / f"p0-d{sample}.f32")
            caps = sorted([32, 65, 128, 200, a.cap])
            expected = [next(d for d in caps if d >= seg["frames"]) for seg in rows[0]["segments"]]
            observed = [n["archive"] for n in rows[0]["neuron"]]
            assert observed == [f"generator_{d}.dla" for d in expected], (sample, observed, expected)
            checks[str(sample)] = {"against_p0": ver, "archives": observed,
                                   "new_archive_used": a.cap in expected}
        if a.cap == 96:  # A separate reused d=92 prompt, never used to build the D96 TFLite.
            prompt = dev.old + "/d92"
            audio = out / "holdout-d92.f32"
            log = dev.collect(dev.common(model_files["candidate"], "smart")
                              + " " + shlex.join([prompt, "holdout.f32", "1", "0", "4"]), out / "holdout-d92.log")
            row, = infer(log, 92)
            dev.pull(dev.remote + "/holdout.f32", audio)
            dev.pull(dev.offline + "/offline-check-2.f32", out / "p0-d92.f32")
            old_cpu = out / "cpu-d92.f32"
            copyfile(ROOT / "experiments/smart-cpu-abba/cpu-d92.f32", old_cpu)
            checks["holdout-92"] = {"against_p0": quality(audio, out / "p0-d92.f32"),
                                    "against_cpu": quality(audio, old_cpu), "archive": row["neuron"][0]["archive"]}
        result["single_run_regressions_and_quality_only"] = checks
        result.update(case_frames=case, candidate_capacity=a.cap, original_capacity=larger,
                      candidate_bucket_bytes=(cad / arch).stat().st_size,
                      candidate_optimized_onnx_bytes=(cad / "candidate-optimized.onnx").stat().st_size,
                      peak_rss_delta_KiB=result["candidate"]["peak_rss_KiB"] - result["baseline"]["peak_rss_KiB"],
                      whole_hot_gain_pct=(1 - result["candidate"]["hot_ms"]["p50"] /
                                           result["baseline"]["hot_ms"]["p50"]) * 100)
        assert result["baseline"]["vs_verified_P0"]["float_bitwise"], result["baseline"]
        write_json(out / "summary.json", result)
        checksums = json.loads((cad / "checksums.json").read_text(encoding="utf-8"))
        checksums["candidate-optimized.onnx"] = checksum(cad / "candidate-optimized.onnx")
        actual = dict((name, digest) for digest, name in (line.split() for line in dev.shell(
            f"cd {dev.remote} && sha256sum {arch} smart.onnx candidate-optimized.onnx").splitlines()))
        write_json(out / "checksums.json", {"host": checksums, "device_sha256": actual})
        assert all(checksums[name]["sha256"] == digest for name, digest in actual.items())
    finally:
        dev.clean()


if __name__ == "__main__":
    main()
