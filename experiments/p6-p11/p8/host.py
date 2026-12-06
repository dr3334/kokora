"""Build P8 host candidates without modifying the archived generator studies."""
from pathlib import Path
import argparse
from collections import Counter
import json
import shutil
import sys

import flatbuffers
import numpy as np
import onnx
import onnxruntime as ort
from ai_edge_litert._pywrap_tensorflow_lite_calibration_wrapper import CalibrationWrapper
from ai_edge_litert.interpreter import Interpreter, OpResolverType

H = Path(__file__).resolve().parent
ROOT = H.parents[2]
Q = ROOT / "quant/generator"
MODELS = H / "models"
EVIDENCE = H / "host"
for d in (MODELS, EVIDENCE):
    d.mkdir(exist_ok=True)

sys.path[:0] = [str(Q), str(ROOT / "vocoder")]
from mixed import read, audit, make
import mixed
from evaluate import quality, SHAPES
from bucket import pack

BASIC = ROOT / "vocoder/bucket-fold/late.tflite"
ORIGINAL = ROOT / "models/kokoro-v1.0/onnx/model.onnx"
REF = json.loads((Q / "corpus/manifest.json").read_text(encoding="utf-8"))
CASES = [
    ("cal8", "Go.", "ɡˈoʊ.", 1.6, "am_michael"),
    ("cal9", "Please speak.", "plˈiz spˈik.", 1.2, "af_bella"),
    ("cal10", "Well done!", "wˈɛl dˈʌn!", 1.2, "af_heart"),
    ("cal11", "Right here.", "ɹˈaɪt hˈɪɹ.", 0.92, "af_bella"),
]
SEGMENT = "/decoder/decoder/generator/conv_post/Conv_output_0"


def save(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def session(m):
    so = ort.SessionOptions()
    so.intra_op_num_threads = 4
    return ort.InferenceSession(m, sess_options=so, providers=["CPUExecutionProvider"])


def augment():
    names = json.loads((ROOT / "vocoder/bucket-fold/reference.json").read_text())["inputs"]
    m = onnx.load(ORIGINAL)
    vi = {v.name: v for v in m.graph.value_info}
    m.graph.output.extend([vi[k] for k in names])
    s = session(m.SerializeToString())
    vocab = json.loads((ROOT / "models/kokoro-v1.0/tokenizer.json").read_text())["model"]["vocab"]
    rows = []
    for idx, text, ph, speed, voice in CASES:
        src = (ROOT / "models/kokoro-v1.0/voices" if voice == "af_heart" else Q / "voices") / (voice + ".bin")
        style = np.fromfile(src, "<f4").reshape(-1, 1, 256)[len(ph)]
        ids = np.array([[0, *[vocab[c] for c in ph], 0]], dtype="<i8")
        a, noise, gs = s.run(names, {"input_ids": ids, "style": style, "speed": np.array([speed], "<f4")})
        d = a.shape[2] // 2
        if not 1 <= d <= 65:
            raise ValueError(f"{idx} duration {d} not in d65; do not truncate")
        dest = EVIDENCE / idx
        dest.mkdir(exist_ok=True)
        for i, val in enumerate(pack(a, noise, gs)):
            val.astype("<f4", copy=False).tofile(dest / f"in{i}.f32")
        rows.append(dict(id=idx, text=text, phonemes=ph, speed=speed, voice=voice, d=d))
    save(EVIDENCE / "calibration-manifest.json", {"archived_train": [r for r in REF if r["split"] == "train"], "added_train": rows})
    return [EVIDENCE / r["id"] for r in rows]


def calibrate(src, dest, training, strict=False):
    reference_bytes = src.read_bytes()  # Keep model bytes alive during native calls.
    cal = CalibrationWrapper(reference_bytes, [], [])
    cal.Prepare()
    for directory in training:
        cal.FeedTensor(cut(directory))
        print("cal", src.name, directory.name, flush=True)
    dest.parent.mkdir(exist_ok=True)
    if strict:
        i8, i32 = np.dtype("i1").num, np.dtype("<i4").num
        dest.write_bytes(cal.QuantizeModel(i8, i8, False, i8, i32, False, False))
    else:
        dest.write_bytes(cal.Calibrate())


def cut(d):
    return [np.fromfile(d / f"in{i}.f32", "<f4").reshape(shape) for i, shape in enumerate(SHAPES)]


def interpreter(path):
    return Interpreter(model_path=str(path), num_threads=4)


def run_lite(lite, inputs):
    r = []
    for info, val in zip(lite.get_input_details(), inputs, strict=True):
        if info["dtype"] == np.int8:
            sc, z = info["quantization"]
            q = np.rint(val / sc) + z
            val = q.clip(-128, 127).astype("i1")
            r.append({"tensor": info["name"], "below_window": int((q < -128).sum()), "above_window": int((q > 127).sum())})
        lite.set_tensor(info["index"], val)
    lite.invoke()
    return r


def decoded(raw, info):
    if raw.dtype != np.int8:
        return raw
    sc, z = info["quantization"]
    return (raw.astype("<f4") - z) * sc


def waveline(y, ref):
    a = np.asarray(y).ravel()
    return dict(samples=a.size, peak_fs=float(np.max(np.abs(a))), outside_fs=int((np.abs(a) > 1).sum()),
                pcm16_would_clamp=int(((np.rint(a * 32768) < -32768) | (np.rint(a * 32768) > 32767)).sum()),
                **quality(a, ref))


def qparams(fname):
    l = interpreter(fname)
    def describe(t):
        q = t["quantization_parameters"]
        return dict(name=t["name"], index=t["index"], shape=t["shape"].tolist(), dtype=np.dtype(t["dtype"]).name,
                    scale=q["scales"].tolist(), zero_point=q["zero_points"].tolist(), axis=int(q["quantized_dimension"]))
    return {"inputs": [describe(t) for t in l.get_input_details()], "outputs": [describe(t) for t in l.get_output_details()]}


def qparam_table(files):
    archive = {}
    for key, fname in files.items():
        m = read(fname)
        g = m.subgraphs[0]
        rows = []
        for i, t in enumerate(g.tensors):
            q = t.quantization
            if q is None or q.scale is None or not len(q.scale):
                continue
            rows.append(dict(tensor=i, name=t.name.decode(), dtype=mixed.TYPES[t.type],
                             shape=list(map(int, t.shape)) if t.shape is not None else None,
                             scale=list(map(float, q.scale)), zero_point=list(map(int, q.zeroPoint)) if q.zeroPoint is not None else [],
                             axis=int(q.quantizedDimension)))
        archive[key] = {"abi": qparams(fname), "kernel_audit": audit(m), "quantized_tensors": rows}
    save(EVIDENCE / "qparams.json", archive)


def taps(files):
    ids = [12, 254, 255, 257, 267, 270, 274, 275, 329, 331, 661, 715, 810, 1399, 1492, 1837, 2079]
    f = read(files["fp32_reciprocal"])
    g = f.subgraphs[0]
    names = [g.tensors[g.operators[k].outputs[0]].name for k in ids]
    arrays = {}
    result = {}
    for tag, path in files.items():
        m = read(path)
        g = m.subgraphs[0]
        byname = {t.name: i for i, t in enumerate(g.tensors)}
        g.outputs = [byname[n] for n in names]
        b = flatbuffers.Builder(1024)
        b.Finish(m.Pack(b), file_identifier=b"TFL3")
        l = Interpreter(model_content=bytes(b.Output()), num_threads=4,
                        experimental_op_resolver_type=OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES)
        l.allocate_tensors()
        inputs = cut(Q / "corpus/dev0")
        sat = run_lite(l, inputs)
        rows = []
        for i, info in enumerate(l.get_output_details()):
            raw = l.get_tensor(info["index"])
            data = decoded(raw, info)
            arrays[f"{tag}_{i}_raw"] = raw
            arrays[f"{tag}_{i}_f32"] = data
            scale, zp = info["quantization"]
            r = {"topological_fp32_op": ids[i], "name": info["name"], "shape": list(data.shape),
                 "dtype": str(raw.dtype), "scale": scale, "zero_point": zp, "min": float(data.min()), "max": float(data.max())}
            if raw.dtype == np.int8:
                ref = arrays[f"fp32_reciprocal_{i}_f32"]
                quant_ref = np.rint(ref / scale) + zp
                r.update(qmin_count=int((raw == -128).sum()), qmax_count=int((raw == 127).sum()),
                         float_ref_outside_window=int(((quant_ref < -128) | (quant_ref > 127)).sum()),
                         **quality(data, ref))
            rows.append(r)
        result[tag] = {"input_quantize_saturation": sat, "taps": rows}
    np.savez_compressed(EVIDENCE / "dev0-activations.npz", **arrays)
    save(EVIDENCE / "dev0-activations.json", result)


def compare(files, filename):
    model = onnx.load(ORIGINAL)
    extracted = onnx.utils.Extractor(model).extract_model([SEGMENT], ["waveform"])
    del model
    tail = session(extracted.SerializeToString())
    rows = {}
    for tag, path in files.items():
        lite = interpreter(path)
        lite.allocate_tensors()
        current = {}
        for r in REF:
            if r["split"] != "dev":
                continue
            d = Q / "corpus" / r["id"]
            with np.load(d / "ref.npz") as gold:
                insat = run_lite(lite, cut(d))
                out = lite.get_output_details()[0]
                y = decoded(lite.get_tensor(out["index"]), out)[:, :, :r["d"]*120+1].copy()
                w = tail.run(["waveform"], {SEGMENT: y})[0]
                current[r["id"]] = {"input_saturation": insat, "spectral": quality(y, gold["segment"]),
                                    "waveform": waveline(w, gold["wave"])}
        rows[tag] = current
        save(EVIDENCE / filename, rows)
        print(tag, [v["waveform"].get("snr_db") for v in current.values()], flush=True)
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--phase", choices=["calibrate", "candidates", "probe"], required=True)
    a = p.parse_args()
    strict = Q / "reciprocal-strict.tflite"
    strict_more = MODELS / "strict_recal.tflite"
    recalfp = MODELS / "recal/calibrated.tflite"
    if a.phase == "calibrate":
        training = [Q / "corpus" / r["id"] for r in REF if r["split"] == "train"] + augment()
        calibrate(Q / "reciprocal.tflite", strict_more, training, strict=True)
        calibrate(BASIC, recalfp, training)
        return
    if a.phase == "probe":
        taps({"fp32_reciprocal": Q / "reciprocal.tflite", "strict": strict, "strict_recal": strict_more})
        return
    # Original corpus range calibration retained for un-recalibrated arms.
    old = MODELS / "original"
    old.mkdir(exist_ok=True)
    calibration = old / "calibrated.tflite"
    if not calibration.exists():
        shutil.copyfile(Q / "calibrated.tflite", calibration)
    for choice in ["affine_t", "fc_noise", "fc_noise0"]:
        mixed.HERE = old
        make(choice)
    mixed.HERE = recalfp.parent
    for choice in ["fc_noise", "fc_noise0"]:
        make(choice)
    files = {"float": BASIC, "strict": strict, "strict_recal": strict_more,
             "affine_float_nonlinears": old / "affine_t/model.tflite", "noise12_old": old / "fc_noise/model.tflite",
             "noise6_old": old / "fc_noise0/model.tflite", "noise12_recal": mixed.HERE / "fc_noise/model.tflite",
             "noise6_recal": mixed.HERE / "fc_noise0/model.tflite"}
    # Finalists first, then diagnostic arms. This does not use test data.
    rows = compare({k: v for k, v in files.items() if k.startswith("noise")}, "dev-finalists.json")
    candidate = max((k for k in files if k.startswith("noise")),
                    key=lambda k: (min(v["waveform"]["snr_db"] for v in rows[k].values()),
                                   -files[k].stat().st_size))
    save(EVIDENCE / "selected.json", dict(candidate=candidate, relative_model=files[candidate].relative_to(H).as_posix(),
                                        criterion="highest minimax waveform SNR on dev0-2; tie: smaller TFLite; exact tie: retain original calibration",
                                        finalists=[k for k in files if k.startswith("noise")],
                                        test_data_used_in_selection=False))
    qparam_table(files)
    rows.update(compare({k: v for k, v in files.items() if not k.startswith("noise")}, "dev-diagnostic.json"))
    save(EVIDENCE / "dev.json", rows)


if __name__ == "__main__":
    main()


