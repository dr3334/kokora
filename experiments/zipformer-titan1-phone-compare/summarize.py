"""Validate two paired, Android-recorded blocks and score each WAV once."""
import argparse
from collections import Counter, defaultdict
import csv
import json
import math
from pathlib import Path
import sys

from measure import CASES, HERE

sys.path.insert(0, str(HERE.parent / "zipformer-titan1-cpu"))
from summarize import distribution, read_refs, score, tokens


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("run", nargs="?", type=Path, default=HERE / "run-01")
    run = p.parse_args().run
    refs, sample_counts = read_refs()
    report = {"wav_count": len(refs), "audio_s": sum(sample_counts.values()) / 16000, "cases": {}}
    model_bytes = read_json(run / "model-bytes.json")
    paired = {wav: {"wav": wav, "split": split, "ref": ref} for wav, (split, ref) in refs.items()}
    for case in CASES:
        blocks, all_rows, by_wav = [], [], defaultdict(list)
        for block in ("01", "02"):
            stem = run / f"{case}-{block}"
            events = [json.loads(line) for line in stem.with_suffix(".jsonl").read_text(encoding="utf-8").splitlines()]
            load, mem = events[0], events[-1]
            meta = read_json(stem.with_suffix(".json"))
            if (load["kind"], load["threads"], load["provider"], load["mode"], load["version"], mem["kind"]) != (
                "load", 1, "cpu", "fast", "qwen-asr-demo-sherpa-mnn", "memory"
            ) or meta["exit_code"] != 0:
                raise ValueError(f"Invalid device config/run: {stem}")
            if sum(r["kind"] == "warmup" for r in events) != 2 or mem["peak_rss_kib"] <= 0:
                raise ValueError(f"Missing setup/metrics: {stem}")
            rows = [r for r in events if r["kind"] == "wav"]
            if Counter(r["wav"] for r in rows) != Counter(sample_counts.keys()):
                raise ValueError(f"Different WAVs: {stem}")
            for row in rows:
                if (not math.isfinite(row["ms"]) or row["ms"] <= 0 or row["steps"] <= 0
                        or row["samples"] != sample_counts[row["wav"]] or not isinstance(row["text"], str)):
                    raise ValueError(f"Invalid WAV result: {row}")
                by_wav[row["wav"]].append(row)
            all_rows.extend(rows)
            blocks.append({**meta, "rtf": 16 * sum(r["ms"] for r in rows) / sum(r["samples"] for r in rows),
                           "load_ms": load["ms"], "peak_rss_kib": mem["peak_rss_kib"],
                           "end_pss_kib": mem["end_pss_kib"]})
        quality = defaultdict(lambda: {"edits": 0, "reference_units": 0})
        key = case.replace("-", "_")
        for wav, rows in by_wav.items():
            split, reference = refs[wav]
            hypotheses = {tuple(tokens(split, r["text"])) for r in rows}
            if len(hypotheses) != 1 or rows[0]["steps"] != rows[1]["steps"]:
                raise ValueError(f"Nonrepeatable decode: {case}, {wav}")
            text = rows[0]["text"]
            diffs, n = score(split, reference, text)
            quality[split]["edits"] += diffs
            quality[split]["reference_units"] += n
            paired[wav].update({f"{key}_text": text, f"{key}_edits": diffs,
                                f"{key}_steps": rows[0]["steps"],
                                f"{key}_ms01": rows[0]["ms"], f"{key}_ms02": rows[1]["ms"]})
        for q in quality.values():
            q["rate_pct"] = 100 * q["edits"] / q["reference_units"]
        report["cases"][case] = {
            "model_bytes": model_bytes[case], "blocks": blocks, "quality": quality,
            "rtf": 16 * sum(r["ms"] for r in all_rows) / sum(r["samples"] for r in all_rows),
            "latency_ms": distribution([r["ms"] for r in all_rows]),
            "peak_rss_kib": max(b["peak_rss_kib"] for b in blocks),
        }
    report["demo_vs_small_fp32_normalized_matches"] = sum(
        tokens(r["split"], r["demo_0220_text"]) == tokens(r["split"], r["small_fp32_text"]) for r in paired.values())
    report["same_decode_steps_all_cases"] = sum(
        len({r[f"{case.replace('-', '_')}_steps"] for case in CASES}) == 1 for r in paired.values())
    (run / "summary.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    with (run / "paired.csv").open("w", newline="", encoding="utf-8-sig") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(next(iter(paired.values()))))
        writer.writeheader()
        writer.writerows(paired.values())
    for name, row in report["cases"].items():
        print(f"{name}: RTF {row['rtf']:.5f}, p50 {row['latency_ms']['p50']:.2f} ms, "
              f"p95 {row['latency_ms']['p95']:.2f} ms, RSS {row['peak_rss_kib']/1024:.1f} MiB; "
              + ", ".join(f"{k}: {v['rate_pct']:.2f}%" for k,v in row["quality"].items()))


if __name__ == "__main__":
    main()
