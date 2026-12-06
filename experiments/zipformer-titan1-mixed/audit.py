"""Audit the same-WAV quality gate and keep performance separate from long-stream stress."""

import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
import re
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "zipformer-titan1-cpu"))
from summarize import distribution, read_refs, score, tokens, validate_block


def compare_text(split, got, want):
    edits, units = score(split, want, got)
    return {"same": tokens(split, got) == tokens(split, want),
            "distance": edits, "reference_units": units}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("run", nargs="?", type=Path, default=HERE / "run-01")
    args = p.parse_args()
    dest = args.run
    refs, samples = read_refs()
    stress = json.loads((HERE / "fixtures/stress.json").read_text(encoding="utf-8"))
    prior = HERE.parent / "zipformer-titan1-alt/run-01/per-wav.csv"
    with prior.open(encoding="utf-8-sig", newline="") as f:
        old = {r["wav"]: r["fp32_text"] for r in csv.DictReader(f)}
    if old.keys() != refs.keys():
        raise ValueError("The previous ORT FP32 transcript inventory must match all 36 inputs")

    buckets = defaultdict(list)
    failed = []
    for path in sorted(dest.glob("*.jsonl")):
        if not re.search(r"-0[1-3]$", path.stem):
            continue
        meta = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
        if meta["exit_code"]:
            failed.append({**meta, "stdout": path.name, "stderr": path.with_suffix(".stderr").name})
            continue
        events = [json.loads(s) for s in path.read_text(encoding="utf-8").splitlines()]
        if not events or events[0]["kind"] != "load" or events[-1]["kind"] != "memory":
            raise ValueError(f"Incomplete raw data: {path}")
        if (events[0]["provider"], events[0]["threads"]) != ("cpu", 1):
            raise ValueError(f"Wrong provider/threads: {path}")
        rows = [r for r in events if r["kind"] == "wav"]
        counts = {**samples, **{k: v["samples"] for k, v in stress.items()}}
        validate_block(rows, counts)
        if sum(r["kind"] == "warmup" for r in events) != 2:
            raise ValueError(f"Not the prescribed warmup: {path}")
        buckets[meta["case"]].append((meta, events[0], events[-1], rows))
    if not buckets:
        raise ValueError("No runs found")

    merged = {}
    for name, blocks in buckets.items():
        by_wav = defaultdict(list)
        for b in blocks:
            for row in b[3]:
                by_wav[row["wav"]].append(row)
        if any(len({(x["text"], x["steps"]) for x in v}) != 1 for v in by_wav.values()):
            raise ValueError(f"Nonrepeatable decode in {name}")
        merged[name] = by_wav

    per_item = []
    summary = {}
    for name, blocks in buckets.items():
        base = name.split("-", 1)[0] + "-reference"
        is_ref = name == base
        by_wav = merged[name]
        words_match = 0
        quality = defaultdict(lambda: {"edits": 0, "units": 0})
        for wav, (split, ref) in refs.items():
            row = by_wav[wav][0]
            checked = compare_text(split, row["text"], old[wav])
            words_match += checked["same"]
            diffs, units = score(split, ref, row["text"])
            quality[split]["edits"] += diffs
            quality[split]["units"] += units
            per_item.append(dict(case=name, subset=split, wav=wav, reference=ref, fp32_or_backend_baseline=old[wav],
                                 hypothesis=row["text"], normalized_match=checked["same"],
                                 edits_vs_baseline=checked["distance"], steps=row["steps"]))
        for z in quality.values():
            z["rate_pct"] = 100 * z["edits"] / z["units"]
        long_checks = {}
        for wav, desc in stress.items():
            row = by_wav[wav][0]
            edit, units = score("mixed", desc["ref"], row["text"])
            reference = merged[base][wav][0] if base in merged else None
            check = None if reference is None else compare_text("mixed", row["text"], reference["text"])
            same_steps = reference is not None and reference["steps"] == row["steps"]
            long_checks[wav] = {"seconds": desc["seconds"], "steps": row["steps"], "edits_vs_human": edit,
                                "units_in_human": units, "comparison_to_backend_reference": check,
                                "same_step_count": same_steps}
            per_item.append(dict(case=name, subset="stress", wav=wav, reference=desc["ref"],
                                 fp32_or_backend_baseline=reference["text"] if reference else "",
                                 hypothesis=row["text"], normalized_match=check["same"] if check else None,
                                 edits_vs_baseline=check["distance"] if check else None, steps=row["steps"]))
        keep = [r for wav in refs for r in by_wav[wav]]
        payload = json.loads((dest / f"{name}-deployment.json").read_text(encoding="utf-8"))
        good = (words_match == len(refs) and all(
            m["comparison_to_backend_reference"]["same"] and m["same_step_count"]
            for m in long_checks.values())) if base in merged else None
        summary[name] = {"gate_passed": good, "is_reference": is_ref,
                         "aligned_wavs_vs_ort_fp32": words_match, "quality": dict(quality),
                         "stress": long_checks, "iso_wav_ms": distribution([r["ms"] for r in keep]),
                         "iso_wav_rtf": 16 * sum(r["ms"] for r in keep) / sum(r["samples"] for r in keep),
                         "peak_rss_kib_including_stress": max(b[2]["peak_rss_kib"] for b in blocks),
                         "end_pss_kib_including_stress": [b[2]["end_pss_kib"] for b in blocks],
                         "load_ms_including_same_preloaded_wavs": [b[1]["ms"] for b in blocks],
                         "model_bytes_including_vocab": sum(z for f,z in payload["files"].items() if f.startswith("model/")),
                         "deployed_package_bytes": payload["package_total_bytes"]}
        note = "reference" if is_ref else ("accept" if good else "reject" if good is False else "await reference")
        v = summary[name]
        print(f"{name}: {note}; {words_match}/36; RTF={v['iso_wav_rtf']:.5f};"
              f" RSS={v['peak_rss_kib_including_stress']/1024:.1f} MiB",
              {wav: d["comparison_to_backend_reference"]["distance"] if d["comparison_to_backend_reference"] else None
               for wav, d in long_checks.items()})

    (dest / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (dest / "failed-runs.json").write_text(json.dumps(failed, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    with (dest / "paired.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(per_item[0]))
        writer.writeheader()
        writer.writerows(per_item)


if __name__ == "__main__":
    main()
