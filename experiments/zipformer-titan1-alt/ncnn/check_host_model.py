"""Exercise the exact model with the official host wheel; don't report host timings."""

import argparse
import json
import wave
from pathlib import Path

import numpy as np
import sherpa_ncnn


def check(model, wav):
    stem = {part: model / f"{part}_jit_trace-pnnx.ncnn" for part in ("encoder", "decoder", "joiner")}
    encoder_header = stem["encoder"].with_suffix(".ncnn.param").read_text().splitlines()[2].split()
    assert encoder_header[:4] == ["SherpaMetaData", "sherpa_meta_data1", "0", "0"]
    assert {"0=2", "1=32", "3=7", "15=1"} <= set(encoder_header[4:])
    for part in ("decoder", "joiner"):
        with stem[part].with_suffix(".ncnn.bin").open("rb") as f:
            assert int.from_bytes(f.read(4), "little") == 0x01306B47

    kwargs = {f"{part}_{ext}": str(path.with_suffix(f".ncnn.{ext}"))
              for part, path in stem.items() for ext in ("param", "bin")}
    wrapper = sherpa_ncnn.Recognizer(tokens=str(model / "tokens.txt"), num_threads=1,
                                   decoding_method="greedy_search", enable_endpoint_detection=False, **kwargs)
    with wave.open(str(wav), "rb") as file:
        assert (file.getnchannels(), file.getsampwidth(), file.getframerate()) == (1, 2, 16000)
        samples = np.frombuffer(file.readframes(file.getnframes()), dtype="<i2").astype(np.float32) / 32768
    assert samples.size == 160850

    def run(recognizer):
        stream = recognizer.create_stream()
        steps = 0

        def drain():
            nonlocal steps
            while recognizer.is_ready(stream):
                recognizer.decode_stream(stream)
                steps += 1

        for start in range(0, samples.size, 1600):
            stream.accept_waveform(16000, samples[start:start + 1600])
            drain()
        stream.accept_waveform(16000, np.zeros(4800, dtype=np.float32))
        stream.input_finished()
        drain()
        return steps, recognizer.get_result(stream).text

    steps, text = run(wrapper.recognizer)
    assert (steps, text) == run(wrapper.recognizer)
    assert steps == 32 and "MONDAY" in text.upper() and "星期三" in text
    return {"host_runtime": f"sherpa-ncnn {sherpa_ncnn.__version__} (official Windows wheel)",
            "samples": samples.size, "steps": steps, "text": text, "new_stream_repeat_exact": True}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("wav", type=Path)
    args = parser.parse_args()
    print(json.dumps(check(args.model, args.wav), ensure_ascii=False))
