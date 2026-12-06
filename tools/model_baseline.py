"""Rebuild the actual graph inventory, fixed Kokoro input and CPU reference wave."""
import json
import time
import wave
from collections import Counter
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort

ROOT = Path(__file__).resolve().parents[1]
MODELDIR = ROOT / "models/kokoro-v1.0"
FIX = ROOT / "baseline/fixture"
MODEL = MODELDIR / "onnx/model.onnx"
PHONEMES = "həlˈoʊ wˈɜɹld."
GEN = "/decoder/decoder/generator/"


def save_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main():
    FIX.mkdir(exist_ok=True)
    vocab = json.loads((MODELDIR / "tokenizer.json").read_text())["model"]["vocab"]
    voice = np.fromfile(MODELDIR / "voices/af_heart.bin", dtype="<f4").reshape(-1, 1, 256)
    ids = [vocab[c] for c in PHONEMES]
    inputs = {"input_ids": np.array([[0, *ids, 0]], np.int64), "style": voice[len(ids)], "speed": np.ones(1, np.float32)}
    for name, arr in inputs.items():
        np.save(FIX / name, arr)
    g = onnx.load(MODEL)
    onnx.checker.check_model(g)
    graph = g.graph
    sources = {name: n.name for n in graph.node for name in n.output}
    cuts = sorted({name for n in graph.node if n.name.startswith("/decoder/") for name in n.input if sources.get(name, "").startswith("/encoder/")})
    info = {v.name: v for v in graph.value_info}
    for name in cuts + ["/encoder/Gather_output_0", GEN + "Add_5_output_0", GEN + "conv_post/Conv_output_0"]:
        graph.output.append(info[name])
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 4
    sess = ort.InferenceSession(str(MODEL), sess_options=opts, providers=["CPUExecutionProvider"])
    times = []
    for i in range(3):
        start = time.perf_counter()
        y = sess.run(["waveform"], inputs)[0]
        times.append(round((time.perf_counter() - start)*1000, 3))
        if i == 0:
            waveform = y
        else:
            np.testing.assert_array_equal(waveform, y)
    if waveform.ndim != 2 or waveform.shape[0] != 1 or not np.isfinite(waveform).all() or np.max(np.abs(waveform)) == 0:
        raise RuntimeError("Invalid waveform")
    np.save(FIX / "waveform", waveform)
    pcm = np.rint(np.clip(waveform[0], -1, 1) * 32767).astype("<i2")
    (FIX / "reference.pcm").write_bytes(pcm.tobytes())
    with wave.open(str(FIX / "reference.wav"), "wb") as fh:
        fh.setparams((1, 2, 24000, 0, "NONE", "not compressed"))
        fh.writeframes(pcm.tobytes())
    probe = ort.InferenceSession(g.SerializeToString(), sess_options=opts, providers=["CPUExecutionProvider"])
    names = [v.name for v in graph.output[1:]]
    arrays = dict(zip(names, probe.run(names, inputs)))
    def desc(a): return {"shape": list(a.shape), "dtype": str(a.dtype), "bytes": a.nbytes}
    save_json(FIX / "reference.json", {"text": "Hello world.", "phonemes": PHONEMES, "input_ids": list(map(int, inputs["input_ids"][0])),
        "voice": "af_heart", "voice_row": len(ids), "speed": 1.0, "output": desc(waveform), "sample_rate_hz": 24000,
        "peak": float(np.max(np.abs(waveform))), "rms": float(np.sqrt(np.mean(waveform**2))),
        "desktop_ms": times, "ort_version": ort.__version__, "intra_op_threads": 4, "repeat_bitwise_equal": True,
        "token_durations": arrays["/encoder/Gather_output_0"].reshape(-1).tolist(),
        "probes": {k: desc(a) for k, a in arrays.items()}})
    ops = Counter(n.op_type for n in graph.node)
    save_json(ROOT / "baseline/graph.json", {"ir": g.ir_version, "opset": g.opset_import[0].version,
        "nodes": len(graph.node), "initializers": len(graph.initializer), "operator_types": len(ops),
        "operators": dict(ops.most_common()), "encoder_to_decoder": cuts,
        "sin_nodes": [n.name for n in graph.node if n.op_type == "Sin"]})


if __name__ == "__main__":
    main()
