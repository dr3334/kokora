"""Offline SenseVoice check of the raw request or its pause-edited listening copy."""
import argparse
from collections import Counter
from itertools import groupby
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import wave

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from check_asr import normalize, dump

# Original Smart part edges already delimit phrases. Skip VAD to retain every sample.
ASR = ["wsl", "-d", "Ubuntu-22.04", "--", "env", "OMP_NUM_THREADS=1", "OPENBLAS_NUM_THREADS=1",
       "taskset", "-c", "0", "/mnt/d/sensevoice/bin/llama-funasr-sensevoice", "--backend", "cpu",
       "-m", "/mnt/d/sensevoice/models/sensevoice-small-q8.gguf", "-a"]


def spans(request, *, narrate=False):
    offsets = [0]
    end = 0
    limit = 240 if narrate else 200
    for p in request["parts"]:
        if p["begin"] != end or p["end"] <= end or not 1 <= p["frames"] <= limit:
            raise ValueError(f"Invalid synthesis part: {p}")
        end = p["end"]
        offsets.append(offsets[-1] + 600 * p["frames"])
    if not end or offsets[-1] != request["samples"]:
        raise ValueError("Part lengths do not cover the waveform")
    i = 0
    while i < len(offsets) - 1:
        remaining = (offsets[-1] - offsets[i]) / 24000
        j = len(offsets) - 1
        if remaining > 25:
            target = offsets[i] + 24000 * min(22, remaining / 2)
            j = min(range(i + 1, len(offsets)), key=lambda k: abs(offsets[k] - target))
        yield i, j, offsets[i], offsets[j]
        i = j


def transcribe(wav, request, joins=(), *, narrate=False):
    groups = []
    cuts = [item["removed_samples"] for item in joins]
    def position(offset):
        return offset - sum(max(0, min(offset, end) - start) for start, end in cuts)
    with wave.open(str(wav), "rb") as src, TemporaryDirectory(dir=HERE, prefix="asr-") as tmp:
        if src.getparams()[:4] != (1, 2, 24000, position(request["samples"])):
            raise ValueError("Expected mono 24 kHz PCM16 matching result.json")
        clip = Path(tmp) / "asr.wav"
        path = f"/mnt/{clip.drive[0].lower()}/{clip.as_posix()[3:]}"
        for i, j, a, b in spans(request, narrate=narrate):
            a, b = position(a), position(b)
            pcm = src.readframes(b - a)
            if len(pcm) != 2 * (b - a):
                raise ValueError("Truncated waveform")
            with wave.open(str(clip), "wb") as out:
                out.setparams((1, 2, 24000, 0, "NONE", "not compressed"))
                out.writeframes(pcm)
            run = subprocess.run([*ASR, path], capture_output=True, timeout=120)
            if run.returncode or b"compute failed" in run.stderr:
                raise RuntimeError(f"Parts {i}:{j}: {run.stderr[-500:]}")
            text = run.stdout.decode("utf-8").strip()
            groups.append(dict(parts=[i, j], seconds=[a / 24000, b / 24000], decoded=text))
            print(f"Parts {i}:{j}: {len(normalize(text))} recognized characters", flush=True)
    return groups


def align(ref, got):
    """Minimum character edits with trace: operation and both offsets before each step."""
    d = [list(range(len(got) + 1))]
    for i, x in enumerate(ref, 1):
        row = [i]
        for j, y in enumerate(got, 1):
            row.append(min(d[-1][j] + 1, row[-1] + 1, d[-1][j-1] + (x != y)))
        d.append(row)
    i, j = len(ref), len(got)
    trace = []
    while i or j:
        if i and j and d[i][j] == d[i-1][j-1] + (ref[i-1] != got[j-1]):
            i, j = i - 1, j - 1
            op = "=" if ref[i] == got[j] else "S"
        elif i and d[i][j] == d[i-1][j] + 1:
            i -= 1
            op = "D"
        else:
            j -= 1
            op = "I"
        trace.append((op, i, j))
    return trace[::-1]


def diagnose(ref, groups):
    got = "".join(normalize(g["decoded"]) for g in groups)
    trace = align(ref, got)
    counts = Counter(op for op, _, _ in trace)
    edits = sum(counts[k] for k in "SDI")
    # Map ASR group boundaries onto the global alignment, never the other way round.
    # The native token offsets are phonemes, not Chinese character positions.
    ref_at = [i for op, i, _ in trace if op != "D"] + [len(ref)]
    got_at = [j for op, _, j in trace if op != "I"] + [len(got)]
    a = j = 0
    for g in groups:
        j += len(normalize(g["decoded"]))
        g["ref_range"] = [a, ref_at[j]]
        g["reference"] = ref[a:ref_at[j]]
        a = ref_at[j]
    windows = {}
    for label, i in (("start", 0), ("middle", (len(ref) - 24) // 2), ("end", len(ref) - 24)):
        a, b = max(0, i), min(len(ref), max(0, i) + 24)
        windows[label] = dict(ref_range=[a, b], reference=ref[a:b],
                              recognized=got[got_at[a] if a else 0:got_at[b]])
    errors = []
    for op, run in groupby(trace, key=lambda step: step[0]):
        if op == "=":
            continue
        steps = list(run)
        _, a, b = steps[0]
        n = len(steps)
        extra = "" if op == "D" else got[b:b+n]
        repeat = op == "I" and (got[:b].endswith(extra) or got[b+n:].startswith(extra))
        errors.append(dict(op=op, ref_offset=a, recognized_offset=b, length=n,
                           expected="" if op == "I" else ref[a:a+n], recognized=extra,
                           adjacent_repeat=repeat))
    return dict(asr=ASR, indexing="Zero-based, half-open; character offsets after punctuation removal",
                reference_characters=len(ref), recognized_characters=len(got), character_edits=edits,
                cer=edits / len(ref), substitutions=counts["S"], deletions=counts["D"],
                insertions=counts["I"], windows=windows, errors=errors, groups=groups)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--listen", action="store_true")
    listen = parser.parse_args().listen
    ref = normalize((HERE / "text.txt").read_text(encoding="utf-8-sig"))
    if len(ref) != 800:
        raise ValueError("Expected 800 normalized characters")
    request = json.loads((HERE / "result.json").read_text(encoding="utf-8-sig"))
    suffix = "-listen" if listen else ""
    joins = json.loads((HERE/"joins.json").read_text(encoding="utf-8"))["joins"] if listen else []
    result = diagnose(ref, transcribe(HERE / f"zf_001{suffix}.wav", request, joins))
    dump(HERE / f"asr{suffix}.json", result)
    print(f"{result['character_edits']}/{len(ref)} edits; CER {result['cer']:.2%}")
