"""Prepare one shared bilingual phoneme sequence and two voice banks on WSL."""
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import onnx
import sherpa_onnx as sherpa

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
sys.path.insert(0, str(PROJECT / "hybrid"))
from phoneme_breaks import cut_marks

BUILD = HERE / "build"
LIBRARY = Path.home() / "kokoro-backends/models"
SOURCE = LIBRARY / "modelscope-v1.0"
FRONTEND = LIBRARY / "sherpa-frontend-v1.0"
COMMUNITY = LIBRARY / "community-kokoro-v1.0-MNN"
SCRIPT = json.loads((HERE / "dialogue.json").read_text(encoding="utf-8"))
RATE = 24000


def tts_for(model, voices, lexicon="", debug=False):
    config = sherpa.OfflineTtsKokoroModelConfig(model=str(model), voices=str(voices),
                                                tokens=str(FRONTEND / "tokens.txt"), lexicon=lexicon)
    return sherpa.OfflineTts(sherpa.OfflineTtsConfig(model=sherpa.OfflineTtsModelConfig(
        kokoro=config, num_threads=4, provider="cpu", debug=debug,
    )))


def probe():
    lexicon = ",".join(str(COMMUNITY / name) for name in ("lexicon-us-en.txt", "lexicon-zh.txt"))
    tts = tts_for(FRONTEND / "model.onnx", SOURCE / "af_heart.bin", lexicon, debug=True)
    for n, turn in enumerate(SCRIPT["turns"]):
        print(f"TURN_PROBE_{n}", flush=True)
        g = sherpa.GenerationConfig()
        g.silence_scale = 1.
        if not tts.generate(turn["text"], g).samples:
            raise ValueError(f"Empty phonemizer output for turn {n}")


def main():
    BUILD.mkdir(exist_ok=True)
    calls = subprocess.run([sys.executable, __file__, "--probe"], check=True, text=True,
                           encoding="utf-8", stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    (BUILD / "phonemizer.log").write_text(calls.stdout, encoding="utf-8")
    if re.search(r"OOV (word|character)|Skip unknown token", calls.stdout):
        raise ValueError("A word was skipped by the bilingual front end; see build/phonemizer.log")
    vocab = json.loads((SOURCE / "tokenizer.json").read_text(encoding="utf-8"))["model"]["vocab"]
    by_id = {i: symbol for symbol, i in vocab.items()}
    community_vocab = {ch: int(i) for ch, i in
                       (line.rsplit(" ", 1) for line in (COMMUNITY / "tokens.txt").read_text(
                           encoding="utf-8").splitlines() if line)}
    turns = []
    for i, block in enumerate(re.split(r"^TURN_PROBE_\d+\s*$", calls.stdout, flags=re.M)[1:]):
        sentences = re.findall(r"Sentence \d+ tokens: \[([^\n]+)\]", block)
        phrases = ["".join(by_id[int(x)] for x in re.findall(r"\((\d+)\)", line)) for line in sentences]
        if not phrases or not all(phrases):
            raise ValueError(f"Missing tokens for turn {i}; inspect build/phonemizer.log")
        ipa = " ".join(phrases)
        if any(community_vocab.get(c) != vocab[c] for c in ipa):
            raise ValueError(f"Community and original token IDs differ for turn {i}")
        turns.append({**SCRIPT["turns"][i], "phonemes": ipa, "ids": [vocab[c] for c in ipa]})
    if len(turns) != len(SCRIPT["turns"]):
        raise ValueError("Phonemizer did not handle all turns")

    banks = np.memmap(COMMUNITY / "voices.bin", dtype="<f4", mode="r", shape=(53, 510, 1, 256))
    voices = np.stack([banks[s["community_sid"]] for s in SCRIPT["speakers"]])
    voices.tofile(BUILD / "voices.bin")
    shutil.copyfile(FRONTEND / "tokens.txt", BUILD / "tokens.txt")
    model = onnx.load(FRONTEND / "model.onnx")
    meta = {prop.key: prop.value for prop in model.metadata_props}
    meta["n_speakers"] = str(len(voices))
    meta["speaker_names"] = ",".join(s["voice"] for s in SCRIPT["speakers"])
    onnx.helper.set_model_props(model, meta)
    model_file = BUILD / "dialogue-sherpa.onnx"
    onnx.save(model, model_file)
    del model
    tts = tts_for(model_file, BUILD / "voices.bin")
    target = SCRIPT["target_seconds"] - SCRIPT["gap_ms"] * (len(turns) - 1) / 1000
    speed, trials = 1., []
    for _ in range(4):
        samples = []
        for turn in turns:
            g = sherpa.GenerationConfig()
            g.sid, g.speed, g.silence_scale = turn["speaker"], speed, 1.
            g.tokens = [[turn["phonemes"]]]
            audio = tts.generate("", g)
            if audio.sample_rate != RATE or not audio.samples:
                raise ValueError("Invalid duration calibration audio")
            samples.append(len(audio.samples))
        trials.append((speed, samples))
        seconds = sum(samples) / RATE
        if abs(seconds - target) < .12 and max(samples) <= RATE * 5:
            break
        speed *= seconds / target
    eligible = [(s, ns) for s, ns in trials if max(ns) <= RATE * 5]
    if not eligible:
        raise ValueError("At least one turn exceeds the single-part NPU limit")
    speed, samples = min(eligible, key=lambda v: abs(sum(v[1]) / RATE - target))
    for i, turn in enumerate(turns):
        dest = BUILD / f"turn-{i:02d}"
        dest.mkdir(exist_ok=True)
        np.asarray(turn.pop("ids"), dtype="<i8").tofile(dest / "input_ids.bin")
        cut_marks(turn["phonemes"]).tofile(dest / "cuts.bin")
        np.asarray([speed], dtype="<f4").tofile(dest / "speed.bin")
        voices[turn["speaker"]].tofile(dest / "voice.bin")
        turn.update(folder=dest.name, wsl_calibration_samples=samples[i])
    payload = {**SCRIPT, "turns": turns, "speed": speed, "model_bytes": model_file.stat().st_size}
    (BUILD / "fixture.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"speed {speed:.5f}; calibration {sum(samples) / RATE + SCRIPT['gap_ms'] * (len(turns) - 1) / 1000:.3f} s; per turn: {samples}", flush=True)


if __name__ == "__main__":
    probe() if "--probe" in sys.argv else main()
