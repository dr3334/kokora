"""Check paired Android measurements and score reference-normalized transcripts."""

import argparse
import collections
import csv
import json
import math
import re
import statistics
import unicodedata
import wave
from pathlib import Path

HERE = Path(__file__).resolve().parent
WORD = re.compile(r"[a-z0-9]+(?:'[a-z]+)*|[^\W_]", re.UNICODE)


def tokens(split, text):
    normalized = unicodedata.normalize("NFKC", text).casefold().replace("’", "'")
    if split == "aishell1-test":
        return [ch for ch in normalized if ch.isalnum()]
    return WORD.findall(normalized)


def score(split, reference, hypothesis):
    a, b = tokens(split, reference), tokens(split, hypothesis)
    previous = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        current = [i]
        for j, y in enumerate(b, 1):
            current.append(min(current[-1] + 1, previous[j] + 1, previous[j-1] + (x != y)))
        previous = current
    return previous[-1], len(a)


def pct(values, quantile):
    vals = sorted(values)
    index = (len(vals) - 1) * quantile
    lo, hi = math.floor(index), math.ceil(index)
    return vals[lo] + (index - lo) * (vals[hi] - vals[lo])


def distribution(values):
    return dict(n=len(values), mean=statistics.mean(values), p50=pct(values, .5), p95=pct(values, .95))


def validate_block(rows, samples):
    if collections.Counter(row["wav"] for row in rows) != collections.Counter(samples.keys()):
        raise ValueError("WAV set mismatch or duplicate measured WAV")
    for row in rows:
        if (row["samples"] != samples[row["wav"]] or not 0 < row["decode_ms"] <= row["ms"]
                or row["steps"] <= 0 or not isinstance(row["text"], str)):
            raise ValueError(f"Invalid timing, frame count or result: {row}")


def read_refs():
    refs, samples = {}, {}
    for line in (HERE / "fixtures/refs.tsv").read_text(encoding="utf-8").splitlines():
        name, split, label = line.split("\t", 2)
        name = "wav/" + name
        if name in refs or not label:
            raise ValueError(f"Duplicate or empty label: {name}")
        refs[name] = (split, label)
        with wave.open(str(HERE / "fixtures" / Path(name).name), "rb") as f:
            if (f.getnchannels(), f.getsampwidth(), f.getframerate()) != (1, 2, 16000):
                raise ValueError(f"Wrong format: {name}")
            samples[name] = f.getnframes()
    return refs, samples


def read_rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def load_fast(run, samples):
    by_precision = collections.defaultdict(list)
    blocks = []
    files = sorted(run.glob("fast-*.jsonl"))
    if len(files) != 4:
        raise ValueError("Need four complete ABBA blocks")
    for path, precision in zip(files, ("fp32", "int8", "int8", "fp32")):
        if not path.stem.endswith("-" + precision):
            raise ValueError(f"Wrong ABBA order: {path}")
        rows = read_rows(path)
        if [r["kind"] for r in rows].count("load") != 1 or [r["kind"] for r in rows].count("memory") != 1:
            raise ValueError(f"Missing load or memory result: {path}")
        load = rows[0]
        if (load["kind"], load["threads"], load["provider"], load["mode"]) != ("load", 1, "cpu", "fast"):
            raise ValueError(f"Configuration changed: {path}")
        mem = rows[-1]
        if mem["kind"] != "memory" or mem["peak_rss_kib"] <= 0:
            raise ValueError(f"Missing resident peak: {path}")
        measured = [r for r in rows if r["kind"] == "wav"]
        if len(measured) != 2 * len(samples) or sum(r["kind"] == "warmup" for r in rows) != 2:
            raise ValueError(f"Wrong repeats or warmups: {path}")
        for round_number in (0, 1):
            validate_block([r for r in measured if r["round"] == round_number], samples)
        by_precision[precision].extend(measured)
        meta = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
        blocks.append({**meta, "file": path.name, "load_ms": load["ms"],
                       "first_after_load_ms": next(r["ms"] for r in rows if r["kind"] == "warmup"),
                       "peak_rss_kib": mem["peak_rss_kib"], "end_pss_kib": mem["end_pss_kib"],
                       "rtf": sum(r["ms"] for r in measured) / (sum(r["samples"] for r in measured) / 16)})
    return by_precision, blocks


def summarize(run):
    refs, samples = read_refs()
    by_precision, blocks = load_fast(run, samples)
    table = {}
    for name, (split, ref) in refs.items():
        item = {"wav": name, "split": split, "audio_s": samples[name] / 16000, "ref": ref}
        for precision in ("fp32", "int8"):
            rows = [r for r in by_precision[precision] if r["wav"] == name]
            outputs = {r["text"] for r in rows}
            if len(outputs) != 1:
                raise ValueError(f"Non-deterministic output for {name}, {precision}: {outputs}")
            text = outputs.pop()
            errors, count = score(split, ref, text)
            item[f"{precision}_text"] = text
            item[f"{precision}_errors"] = errors
            item[f"{precision}_ref_units"] = count
            item[f"{precision}_p50_ms"] = pct([r["ms"] for r in rows], .5)
        table[name] = item
    summary = {"blocks": blocks, "unique_wavs": len(refs), "unique_audio_s": sum(samples.values()) / 16000,
               "metrics": {}, "paced": {}, "smoke": {},
               "raw_transcripts_differ_on_n_wavs": sum(row["fp32_text"] != row["int8_text"] for row in table.values())}
    for precision, rows in by_precision.items():
        metric = {}
        for split in ["all", *sorted({s for s, _ in refs.values()})]:
            keep = [r for r in rows if split == "all" or refs[r["wav"]][0] == split]
            measured_ms = sum(r["ms"] for r in keep)
            parts = [r for r in table.values() if split == "all" or r["split"] == split]
            audio_s = sum(r["samples"] for r in keep) / 16000
            item = {"wav_ms": distribution([r["ms"] for r in keep]),
                    "decode_ms": distribution([r["decode_ms"] for r in keep]),
                    "decode_step_weighted_mean_ms": sum(r["decode_ms"] for r in keep) / sum(r["steps"] for r in keep),
                    "rtf": measured_ms / (1000 * audio_s),
                    "unique_wavs": len(parts)}
            if split != "all":
                e = sum(r[f"{precision}_errors"] for r in parts)
                n = sum(r[f"{precision}_ref_units"] for r in parts)
                item.update(errors=e, reference_units=n, error_rate_pct=100*e/n,
                            error_metric="CER" if split == "aishell1-test" else "WER")
            metric[split] = item
        metric["libri_mean_split_wer_pct"] = statistics.mean(
            metric[s]["error_rate_pct"] for s in ("librispeech-test-clean", "librispeech-test-other"))
        summary["metrics"][precision] = metric

    for mode in ("paced", "smoke"):
        names = []
        for path in sorted(run.glob(f"{mode}-*.jsonl")):
            rows = read_rows(path)
            if rows[0]["kind"] != "load" or rows[-1]["kind"] != "memory":
                raise ValueError(f"Incomplete device output: {path}")
            measured = [r for r in rows if r["kind"] == "wav"]
            if mode == "paced":
                expected = (run / "paced.list").read_text(encoding="ascii").splitlines()
                validate_block(measured, {name: samples[name] for name in expected})
                for r in measured:
                    if r["text"] != table[r["wav"]][f"{path.stem.split('-')[-1]}_text"]:
                        raise ValueError(f"Paced transcription differs from fast for {r['wav']}")
            elif len(measured) != 1 or not measured[0]["text"]:
                raise ValueError(f"Smoke failed: {path}")
            names.append([r["wav"] for r in measured])
            summary[mode][path.stem.split("-")[-1]] = measured
        if set(summary[mode]) != {"int8", "fp32"} or names[0] != names[1]:
            raise ValueError(f"Missing pair for {mode}")
    with (run / "per-wav.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(next(iter(table.values()))))
        writer.writeheader()
        writer.writerows(table.values())
    (run / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("run", type=Path, nargs="?", default=HERE / "run-01")
    summary = summarize(ap.parse_args().run)
    print(json.dumps(summary["metrics"], indent=2))
