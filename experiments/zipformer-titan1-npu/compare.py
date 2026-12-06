"""Verify the device run inventory and summarize a three-way paired experiment."""

import argparse
from collections import Counter, defaultdict
import csv
import json
import math
from pathlib import Path
import statistics
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "zipformer-titan1-cpu"))
from summarize import distribution, read_refs, score, validate_block


def load_run(path):
    reports = []
    readings = defaultdict(list)
    for log in sorted(path.glob("*.jsonl")):
        if not log.name.startswith(("matrix-", "candidate-")):
            continue
        meta = json.loads(log.with_suffix(".json").read_text(encoding="utf-8"))
        backend = meta["backend"]
        rows = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]
        measured = [r for r in rows if r["kind"] == "wav"]
        warm = [r for r in rows if r["kind"] == "warmup"]
        txt = log.with_suffix(".stderr").read_text(encoding="utf-8")
        trace = [json.loads(x[10:]) for x in txt.splitlines() if x.startswith("ZIP_TRACE ")]
        stages = {r["stage"]: r for r in trace if "stage" in r}
        archives = {r["archive"]: r for r in trace if "archive" in r}
        needed = {"encoder", "decoder", "joiner"}
        if (meta["exit"] or rows[0]["kind"] != "load" or rows[-1]["kind"] != "memory" or
                len(warm) != 2 or set(stages) != needed or bool(archives) != (backend == "npu") or
                any(s["calls"] <= 0 or not math.isfinite(s["ms"]) or s["ms"] <= 0 for s in stages.values())):
            raise ValueError(f"Incomplete process, stages, or warmup: {log}")
        _, expected = read_refs()
        if Counter(r["round"] for r in measured) != {0: len(expected), 1: len(expected)}:
            raise ValueError(f"Wrong repeats: {log}")
        for round in (0, 1):
            validate_block([r for r in measured if r["round"] == round], expected)
        encode_calls = sum(r["steps"] for r in measured + warm)
        if stages["encoder"]["calls"] != encode_calls:
            raise ValueError(f"ORT encoder stage calls did not match decode steps: {log}")
        if any(a["calls"] < encode_calls or a["calls"] % encode_calls != 0 or a["bytes_in"] <= 0
               or a["bytes_out"] <= 0 or a["ms"] <= 0 for a in archives.values()):
            raise ValueError(f"Missing expected repeated DLA execution: {log}")
        readings[backend].extend(measured)
        reports.append({"path": str(log.relative_to(HERE)), **meta, "load": rows[0], "memory": rows[-1],
                        "whole_block_rtf": 16 * sum(r["ms"] for r in measured) / sum(r["samples"] for r in measured),
                        "stage": stages, "archives": archives, "encoder_chunks_including_warmup": encode_calls})
    return readings, reports


def analyze(path, cpu_dir=None):
    refs, samples = read_refs()
    reading, report = load_run(path)
    if cpu_dir:
        prior, prior_report = load_run(cpu_dir)
        reading["fp32"], reading["int8"] = prior["fp32"], prior["int8"]
        report = [*report, *(p for p in prior_report if p["backend"] != "npu")]
    if any(len(reading[b]) != len(refs) * 4 for b in ("fp32", "int8", "npu")):
        raise ValueError("Expected two complete processes and four repeats per backend.")

    paired = []
    for wav, (split, ref) in refs.items():
        row = dict(wav=wav, split=split, duration_s=samples[wav] / 16000, reference=ref)
        for backend in ("fp32", "int8", "npu"):
            matches = [r for r in reading[backend] if r["wav"] == wav]
            texts = {r["text"] for r in matches}
            if len(texts) != 1:
                raise ValueError(f"Nondeterministic transcription for {backend}, {wav}: {texts}")
            text = texts.pop()
            errors, units = score(split, ref, text)
            row.update({f"{backend}_text": text, f"{backend}_errors": errors,
                        f"{backend}_p50_ms": statistics.median(r["ms"] for r in matches), "reference_units": units})
        paired.append(row)
    results = {}
    for backend, rows in reading.items():
        blocks = [p for p in report if p["backend"] == backend]
        equivalent_steps = sum(p["encoder_chunks_including_warmup"] for p in blocks)
        def stage_total(stage, key):
            return sum(p["stage"][stage][key] for p in blocks)
        result = {"wav_ms": distribution([r["ms"] for r in rows]),
                  "load_ms_mean": statistics.mean(p["load"]["ms"] for p in blocks),
                  "peak_rss_kib": max(p["memory"]["peak_rss_kib"] for p in blocks),
                  "end_pss_kib": [p["memory"]["end_pss_kib"] for p in blocks],
                  "phases_per_chunk_ms_incl_warmup": {name: stage_total(name, "ms") / equivalent_steps
                                                       for name in ("encoder", "decoder", "joiner")},
                  "calls_per_chunk_incl_warmup": {name: stage_total(name, "calls") / equivalent_steps
                                                  for name in ("encoder", "decoder", "joiner")},
                  "npu_calls_per_chunk_incl_warmup": sum(a["calls"] for p in blocks for a in p["archives"].values()) / equivalent_steps,
                  "npu_run_ms_per_chunk_incl_warmup": sum(a["ms"] for p in blocks for a in p["archives"].values()) / equivalent_steps,
                  "npu_bytes_in_per_chunk": sum(a["bytes_in"] for p in blocks for a in p["archives"].values()) / equivalent_steps,
                  "npu_bytes_out_per_chunk": sum(a["bytes_out"] for p in blocks for a in p["archives"].values()) / equivalent_steps,
                  "rtf": 16 * sum(r["ms"] for r in rows) / sum(r["samples"] for r in rows),
                  "quality": {}}
        for subset in sorted({s for s, ref in refs.values()}):
            group = [row for row in paired if row["split"] == subset]
            errors = sum(row[f"{backend}_errors"] for row in group)
            units = sum(row["reference_units"] for row in group)
            result["quality"][subset] = {"errors": errors, "reference_units": units, "pct": 100 * errors / units}
        results[backend] = result
    with (path / "per-wav.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(paired[0]))
        w.writeheader()
        w.writerows(paired)
    answer = {"unique_wavs": len(paired), "audio_seconds": sum(samples.values()) / 16000,
              "npu_raw_transcripts_differ_vs_fp32": sum(p["npu_text"] != p["fp32_text"] for p in paired),
              "results": results, "blocks": report}
    (path / "summary.json").write_text(json.dumps(answer, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("directory", type=Path)
    p.add_argument("--cpu-from", type=Path)
    args = p.parse_args()
    analyze(args.directory.resolve(), args.cpu_from.resolve() if args.cpu_from else None)
