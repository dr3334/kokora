"""Turn one Mandarin input into a WAV through the verified Titan 1 NP7 route."""
import argparse
import json
from pathlib import Path
import re
import shlex
import sys

import numpy as np

from verify_np7 import Device, CAPS, HERE, dump, route, sound


def prepare_input(text, voice, out):
    # Only the public quickstart's text entry needs the Mandarin front end.
    sys.path.insert(0, str(HERE / "fixtures"))
    from prepare import chinese_cut_marks, pinned_voice_storage, zh

    def no_english(fragment):
        raise ValueError(f"Quick start accepts Mandarin text; unsupported fragment: {fragment!r}")

    if re.search("[A-Za-z]", text):
        no_english(text)
    phonemes, *_ = zh.ZHG2P(version="1.1", en_callable=no_english)(text)
    vocab = json.loads((HERE / "source/config.json").read_text(encoding="utf-8"))["vocab"]
    missing = set(phonemes) - vocab.keys()
    if missing or not 0 < len(phonemes) <= 510:
        raise ValueError(f"Expected 1–510 supported Mandarin phonemes; unsupported: {missing!r}")
    ids = np.array([vocab[c] for c in phonemes], dtype="<i8")
    pack = pinned_voice_storage(HERE / "fixtures/voices" / f"{voice}.pt")
    dest = out / "input"
    dest.mkdir()
    result = {
        "input_ids.bin": ids,
        "cuts.bin": chinese_cut_marks(phonemes),
        "speed.bin": np.array([1.0], dtype="<f4"),
        # The smart CLI indexes a bank by the number of content symbols.
        "voice.bin": np.concatenate((pack[:1], pack), axis=0).astype("<f4"),
    }
    for name, values in result.items():
        values.tofile(dest / name)
    dump(out / "input.json", dict(text=text, voice=voice, phonemes=phonemes, symbols=len(ids)))
    return dest, result.keys(), len(ids)


def validate_audio(row, data, symbol_count):
    try:
        parts, archives = route(row)
    except (RuntimeError, StopIteration) as exc:
        raise RuntimeError(f"NPU route not verified: {exc}") from exc
    if not archives:
        raise RuntimeError("NPU route not verified: no DLA executed")
    cursor = 0
    for start, end, frames in parts:
        if start != cursor or not start < end <= symbol_count or not 1 <= frames <= 200:
            raise RuntimeError(f"Incomplete NPU segmentation: {parts}")
        cursor = end
    if cursor != symbol_count or len(data) != row["samples"] or len(data) != sum(p[2] * 600 for p in parts):
        raise RuntimeError("PCM samples do not match the completed NPU segments")
    if not np.isfinite(data).all():
        raise RuntimeError("PCM contains non-finite samples")
    return parts, archives


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("build", "cli", "ort-lib", "out"):
        p.add_argument("--" + name, required=True, type=Path)
    p.add_argument("--serial")
    p.add_argument("--text", default="请坐，我给你倒杯水。")
    p.add_argument("--voice", choices=["zf_094", "zm_010"], default="zf_094")
    a = p.parse_args()
    files = [
        (a.cli, "kokora"),
        (a.ort_lib, "libonnxruntime.so"),
        (a.build / "smart.onnx", "smart.onnx"),
        *((a.build / f"generator_{cap}.dla", f"generator_{cap}.dla") for cap in CAPS),
    ]
    for path, _ in files:
        if not path.is_file() or not path.stat().st_size:
            raise FileNotFoundError(f"Run the quick-start build first; missing {path}")

    a.out.mkdir(parents=True, exist_ok=False)
    fixture, input_files, symbols = prepare_input(a.text, a.voice, a.out)
    device = Device(a.serial, a.out)
    identity = device.shell("getprop ro.product.model; getprop ro.board.platform; getprop ro.product.cpu.abi",
                            name="device")[0].splitlines()
    if identity != ["Titan 1", "mt6897", "arm64-v8a"]:
        raise RuntimeError(f"Expected the verified Titan 1 / mt6897 / arm64-v8a target; got {identity}")
    device.shell("test -r /vendor/lib64/libneuron_runtime.7.so")
    remote = device.shell("mktemp -d /data/local/tmp/kokora.quick.XXXXXX")[0].strip()
    if not re.fullmatch(r"/data/local/tmp/kokora\.quick\.[a-zA-Z0-9]{6}", remote):
        raise RuntimeError("Unexpected device staging path")
    device.remote = remote
    try:
        device.shell(f"mkdir {remote}/input")
        for path, name in files:
            print(f"Push: {name}", flush=True)
            device.call("push", path.resolve(), f"{remote}/{name}")
        for name in input_files:
            device.call("push", fixture.resolve() / name, f"{remote}/input/{name}")
        command = shlex.join(["env", "LD_LIBRARY_PATH=.", "KOKORA_TIMING=1", "taskset", "f0",
                              "./kokora", "smart", "input", "speech.f32", "1", "0", "4"])
        stdout, _ = device.shell(f"cd {remote} && chmod 700 kokora && {command}", name="synthesis")
        trial, = (x for line in stdout.splitlines() if line.startswith("{")
                  for x in [json.loads(line)] if x.get("iteration") == 0)
        raw = np.frombuffer(device.audio("speech"), dtype="<f4")
        parts, archives = validate_audio(trial, raw, symbols)
        sound(a.out / "speech.wav", raw)
        dump(a.out / "result.json",
             dict(samples=len(raw), duration_s=len(raw) / 24000, npu_runs=len(archives), archives=archives,
                  segments=parts, clipped_samples=int(np.count_nonzero(np.abs(raw) > 1))))
        print(f"NPU: {', '.join(archives)}; WAV: {a.out / 'speech.wav'}")
    finally:
        try:
            device.shell(f"rm -rf -- {shlex.quote(remote)}")
        except RuntimeError as exc:
            print(f"Could not clean this run's device directory ({remote}): {exc}", file=sys.stderr)


if __name__ == "__main__":
    main()
