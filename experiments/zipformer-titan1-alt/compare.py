"""Summarize paired Android CPU measurements; reuse the established WER/CER tokenizer."""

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
from summarize import distribution, read_refs, score, tokens, validate_block


def check_texts(split, hypotheses, reference_fp32):
    if len(hypotheses) != 4 or len(set(hypotheses)) != 1:
        raise ValueError(f"Expected four deterministic transcripts, got {hypotheses}")
    text = hypotheses[0]
    return (tokens(split, text) != tokens(split, reference_fp32), text != reference_fp32, text)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("run", type=Path, nargs="?", default=HERE / "run-01")
    p.add_argument("--backends", nargs="+", default=("fp32", "ort-int8", "ncnn", "mnn"),
                   choices=("fp32", "ort-int8", "ncnn", "mnn"))
    args = p.parse_args()
    run = args.run.resolve()
    if "fp32" not in args.backends:
        p.error("Need the FP32 textual reference")
    refs, samples = read_refs()
    measures = defaultdict(list)
    blocks = defaultdict(list)
    brief = {"unique_wavs": len(refs), "audio_s": sum(samples.values()) / 16000, "backends": {}}

    for backend in args.backends:
        for i in (1, 2):
            basename = run / f"{backend}-{i:02}"
            rows = [json.loads(x) for x in basename.with_suffix(".jsonl").read_text(encoding="utf-8").splitlines()]
            meta = json.loads(basename.with_suffix(".json").read_text(encoding="utf-8"))
            if meta["exit_code"] or rows[0]["kind"] != "load" or rows[-1]["kind"] != "memory":
                raise ValueError(f"Incomplete run: {basename}")
            load, peak = rows[0], rows[-1]
            cfg = (load["provider"], load["threads"], load["mode"])
            if cfg != ("cpu", 1, "fast") or peak["peak_rss_kib"] <= 0:
                raise ValueError(f"Invalid configuration or RSS: {basename}, {cfg}")
            warm = [r for r in rows if r["kind"] == "warmup"]
            wavs = [r for r in rows if r["kind"] == "wav"]
            if len(warm) != 2 or Counter(r["round"] for r in wavs) != {0: len(samples), 1: len(samples)}:
                raise ValueError(f"Incomplete repetitions: {basename}")
            for rep in (0, 1):
                items = [r for r in wavs if r["round"] == rep]
                validate_block(items, samples)
                if any(not math.isfinite(r["ms"]) for r in items):
                    raise ValueError(f"Nonfinite timing: {basename}")
            blocks[backend].append({**meta, "load": load, "memory": peak,
                                    "raw": basename.with_suffix(".jsonl").name,
                                    "weighted_rtf": 16 * sum(r["ms"] for r in wavs) / sum(r["samples"] for r in wavs)})
            measures[backend].extend(wavs)

    paired = []
    for wav, (split, ref) in refs.items():
        results = {b: [r for r in measures[b] if r["wav"] == wav] for b in args.backends}
        baseline = results["fp32"][0]["text"]
        row = {"wav": wav, "split": split, "audio_s": samples[wav] / 16000, "ref": ref}
        for b, items in results.items():
            try:
                lex, raw, text = check_texts(split, [x["text"] for x in items], baseline)
            except ValueError as ex:
                raise ValueError(f"{b}, {wav}: {ex}") from ex
            ed, n = score(split, ref, text)
            prefix = b.replace("-", "_")
            row.update({"ref_units": n, f"{prefix}_text": text, f"{prefix}_errors": ed,
                        f"{prefix}_p50_ms": statistics.median(x["ms"] for x in items),
                        f"{prefix}_steps": items[0]["steps"],
                        f"{prefix}_normalized_diff_vs_fp32": lex, f"{prefix}_raw_diff_vs_fp32": raw})
        paired.append(row)
    for b, rows in measures.items():
        stages = blocks[b]
        prefix = b.replace("-", "_")
        result = {"wav_ms": distribution([x["ms"] for x in rows]),
                  "rtf": 16 * sum(x["ms"] for x in rows) / sum(x["samples"] for x in rows),
                  "decode_step_count": sum(x["steps"] for x in rows),
                  "decode_ms_per_step": sum(x["decode_ms"] for x in rows) / sum(x["steps"] for x in rows),
                  "peak_rss_kib": max(x["memory"]["peak_rss_kib"] for x in stages),
                  "end_pss_kib": [x["memory"]["end_pss_kib"] for x in stages],
                  "load_ms": [x["load"]["ms"] for x in stages], "quality": {},
                  "transcripts_text_diff_vs_fp32": sum(r[f"{prefix}_raw_diff_vs_fp32"] for r in paired),
                  "transcripts_normalized_diff_vs_fp32": sum(r[f"{prefix}_normalized_diff_vs_fp32"] for r in paired),
                  "device_processes": stages}
        for split in sorted({s for s, ref in refs.values()}):
            window = [r for r in paired if r["split"] == split]
            count = sum(x[f"{prefix}_errors"] for x in window)
            units = sum(x["ref_units"] for x in window)
            result["quality"][split] = {"errors": count, "units": units, "rate_pct": 100 * count / units}
        for label in ("deployment", "released"):
            info = run / f"{b}-{label}.json"
            if info.exists():
                result[label] = json.loads(info.read_text(encoding="utf-8"))
        smoke = run / f"{b}-smoke.jsonl"
        if smoke.exists():
            result["smoke"] = next(x for line in smoke.read_text(encoding="utf-8").splitlines()
                                   if (x := json.loads(line))["kind"] == "wav")
        brief["backends"][b] = result
    with (run / "per-wav.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(paired[0]))
        writer.writeheader()
        writer.writerows(paired)
    (run / "summary.json").write_text(json.dumps(brief, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    for backend, result in brief["backends"].items():
        quality = ", ".join(f"{k}: {v['rate_pct']:.2f}%" for k, v in result["quality"].items())
        print(f"{backend}: {result['rtf']:.5f} RTF, {result['peak_rss_kib']/1024:.1f} MiB, {quality}")


if __name__ == "__main__":
    main()
