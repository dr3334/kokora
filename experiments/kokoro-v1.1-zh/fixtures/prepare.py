"""Generate exact v1.1-zh phonemes, style rows, ONNX inputs and smart input directories."""
import argparse
import importlib.metadata as md
import json
import os
from pathlib import Path
import pickletools
import re
import shutil
import sys
import zipfile

import numpy as np
from misaki import zh
from misaki.zh_frontend import ZH_MAP

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
SOURCE = HERE.parent / "source"
REPO = "hexgrad/Kokoro-82M-v1.1-zh"
sys.path.insert(0, str(ROOT / "hybrid"))
from phoneme_breaks import cut_marks  # use the established punctuation and IPA guards

# Different phoneme lengths are deliberate; d/bucket assignment is by the model, not estimated.
CASES = (
    ("zh_tiny", "好。", "zf_094"),
    ("zh_short", "你好。", "zf_094"),
    ("zh_short_male", "谢谢。", "zm_010"),
    ("zh_medium_short", "请坐，我给你倒杯水。", "zf_094"),
    ("zh_medium", "早上好，今天是个好天气。", "zf_094"),
    ("zh_medium_male", "列车即将进站，请站在安全线以内。", "zm_010"),
    ("zh_long", "早上好，今天是个好天气。吃过早饭，我们一起去公园散步。", "zf_094"),
    ("zh_long_male", "雨停了，空气很清新。下班以后，我们到河边走走吧。", "zm_010"),
    ("zh_multisegment", "欢迎来到语音实验。这里会逐句播放中文。请留意停顿和声音是否自然。", "zf_094"),
    ("mixed_short", "你好，Hello world。", "zf_094"),
    ("mixed_medium", "早上好，Good morning。下次再见。", "zf_094"),
    ("mixed_medium_male", "请说 Thank you，然后再说 See you soon。", "zm_010"),
    ("mixed_long", "欢迎参加语音测试。请先听 Hello world，再听 Good morning，最后说 Thank you。", "zf_094"),
)
TONES = frozenset("12345")
ZH_SOUNDS = frozenset(ZH_MAP.values()) - set(';:,.!?/—…"()“” 12345')


def dump(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def keep_bytes(path, data):
    if path.exists():
        if path.read_bytes() != data:
            raise ValueError(f"Pre-existing fixture differs: {path}")
    else:
        path.write_bytes(data)


def pinned_voice_storage(path):
    """For the two pinned voice files only: read storage without executing pickle."""
    with zipfile.ZipFile(path) as archive:
        names = archive.namelist()
        prefix = next(x.removesuffix("data.pkl") for x in names if x.endswith("/data.pkl"))
        values = [(op.name, value) for op, value, _ in pickletools.genops(archive.read(prefix + "data.pkl"))
                  if op.name != "BINPUT"]
        expected = [
            ("PROTO", 2), ("GLOBAL", "torch._utils _rebuild_tensor_v2"), ("MARK", None), ("MARK", None),
            ("BINUNICODE", "storage"), ("GLOBAL", "torch FloatStorage"), ("BINUNICODE", "0"),
            ("BINUNICODE", "cpu"), ("BININT", 130560), ("TUPLE", None), ("BINPERSID", None),
            ("BININT1", 0), ("BININT2", 510), ("BININT1", 1), ("BININT2", 256), ("TUPLE3", None),
            ("BININT2", 256), ("BININT2", 256), ("BININT1", 1), ("TUPLE3", None), ("NEWFALSE", None),
            ("GLOBAL", "collections OrderedDict"), ("EMPTY_TUPLE", None), ("REDUCE", None),
            ("TUPLE", None), ("REDUCE", None), ("STOP", None),
        ]
        if values != expected or archive.read(prefix + "byteorder") != b"little":
            raise ValueError(f"Unexpected storage descriptor in pinned voice {path}")
        raw = archive.read(prefix + "data/0")
    data = np.frombuffer(raw, dtype="<f4").reshape(510, 256)
    if not np.isfinite(data).all():
        raise ValueError(f"nonfinites in {path}")
    return data


def voice_bank(label, with_torch):
    source = HERE / "voices" / f"{label}.pt"
    data = pinned_voice_storage(source)
    if with_torch:
        import torch
        official = torch.load(source, map_location="cpu", weights_only=True)
        assert tuple(official.shape) == (510, 1, 256) and official.dtype == torch.float32
        assert official.numpy().reshape(510, 256).tobytes() == data.tobytes(), label
    plain = source.with_suffix(".bin")
    compat = source.with_name(f"{label}.smart.bin")
    keep_bytes(plain, data.tobytes())
    # smart.h selects index [spoken]; KPipeline selects official pack[spoken-1].
    keep_bytes(compat, np.concatenate((data[:1], data), axis=0).astype("<f4").tobytes())
    return data, compat


def chinese_cut_marks(phonemes):
    marks = cut_marks(phonemes)
    for i, current in enumerate(phonemes[:-1]):
        after = phonemes[i + 1]
        if after == "/" or after in TONES or (current in ZH_SOUNDS and after in ZH_SOUNDS):
            marks[i] = 0
        elif current == "/":
            marks[i] = max(2, marks[i])
    return marks


def mandarin_g2p():
    def no_english(text):
        raise ValueError(f"Unexpected English in zh-only generation: {text!r}")

    # Identical Mandarin v1.1 branch selected by official KPipeline(lang_code='z').
    return zh.ZHG2P(version="1.1", en_callable=no_english)


def create_phonemizer(use_mixed):
    traces = []
    if use_mixed:
        # Same English callback as the official model sample make_zh.py, with provenance.
        from kokoro import KPipeline
        en_pipeline = KPipeline(lang_code="a", repo_id=REPO, model=False)

        def english(text):
            rows = list(en_pipeline(text))
            if len(rows) != 1 or not rows[0].phonemes or any(
                    not t.phonemes for t in rows[0].tokens if re.search("[A-Za-z]", t.text)):
                raise ValueError(f"English fragment was empty, skipped a word, or chunked: {text!r}")
            trace = {"text": text, "phonemes": rows[0].phonemes}
            traces.append(trace)
            return trace["phonemes"]

        zh_pipeline = KPipeline(lang_code="z", repo_id=REPO, model=False, en_callable=english)

        def phonemize(text):
            rows = list(zh_pipeline(text))
            if len(rows) != 1:
                raise ValueError(f"Unexpected chunking for {text!r}")
            return rows[0].phonemes
    else:
        phonemizer = mandarin_g2p()
        phonemize = lambda s: phonemizer(s)[0]

    return phonemize, traces


def prepare(use_mixed, out=HERE):
    phonemize, traces = create_phonemizer(use_mixed)
    banks = {label: voice_bank(label, use_mixed) for label in ("zf_094", "zm_010")}
    config = json.loads((SOURCE / "config.json").read_text(encoding="utf-8"))
    vocab = config["vocab"]
    previous = json.loads((ROOT / "models/kokoro-v1.0/tokenizer.json").read_text(encoding="utf-8"))["model"]["vocab"]
    assert vocab[" "] == 16, "smart space ID assumption would be invalid"
    out.mkdir(parents=True, exist_ok=True)
    dump(out / "vocab.json", vocab)
    dump(out / "vocab-diff.json", {
        "v1_0_size": len(previous), "v1_1_size": len(vocab), "v1_1_embedding_size": config["n_token"],
        "v1_1_only": {key: vocab[key] for key in vocab if key not in previous},
        "v1_0_only": {key: previous[key] for key in previous if key not in vocab},
        "changed_shared_ids": {key: [previous[key], vocab[key]] for key in vocab.keys() & previous.keys()
                               if previous[key] != vocab[key]},
    })
    rows = []
    for case, text, label in CASES:
        if re.search("[A-Za-z]", text) and not use_mixed:
            continue
        traces.clear()
        phonemes = phonemize(text)
        missing = set(phonemes) - vocab.keys()
        if missing or not 0 < len(phonemes) <= 510:
            raise ValueError(f"{case}: unsupported symbols {missing!r} or empty/long phonemes")
        if re.search("[A-Za-z]", text) and not traces:
            raise ValueError(f"{case}: no English phonemes produced")
        ids = np.array([vocab[c] for c in phonemes], dtype="<i8")
        assert not np.any(ids == 0)
        l = ids.size
        reference, compat_path = banks[label]
        style = np.asarray(reference[l - 1:l], dtype="<f4")
        speed = np.array([1.], dtype="<f4")
        original_ids = np.pad(ids, (1, 1)).reshape(1, -1).astype("<i8")
        dest = out / "cases" / case
        onnxdir, smartdir = dest / "onnx", dest / "smart"
        for directory in (onnxdir, smartdir):
            directory.mkdir(parents=True, exist_ok=True)
        for name, value in (("input_ids", original_ids), ("style", style), ("speed", speed)):
            path = onnxdir / f"{name}.npy"
            if path.exists():
                former = np.load(path, allow_pickle=False)
                assert former.shape == value.shape and former.dtype == value.dtype and former.tobytes() == value.tobytes()
            else:
                np.save(path, value, allow_pickle=False)
            keep_bytes(onnxdir / f"{name}.bin", value.tobytes())
        keep_bytes(smartdir / "input_ids.bin", ids.tobytes())
        marks = chinese_cut_marks(phonemes)
        keep_bytes(smartdir / "cuts.bin", marks.tobytes())
        keep_bytes(smartdir / "speed.bin", speed.tobytes())
        path = smartdir / "voice.bin"
        if not path.exists():
            try:
                os.link(compat_path, path)
            except OSError:
                shutil.copyfile(compat_path, path)
        actual = np.fromfile(path, dtype="<f4").reshape(-1, 256)
        assert actual.shape == (511, 256) and actual[l].tobytes() == style[0].tobytes(), case
        info = {
            "name": case, "text": text, "phonemes": phonemes, "content_token_ids": ids.tolist(),
            "onnx_input_ids": original_ids.tolist(), "voice": label, "speed": 1.0,
            "phoneme_length": l, "official_pack_shape": [510, 1, 256], "official_style_row_zero_based": l - 1,
            "existing_smart_style_row_zero_based": l, "smart_voice_bank_shape": [511, 256],
            "english_callback": traces.copy(), "cuts": marks.tolist(), "validation": "input ABI only; d is model-predicted",
            "onnx_inputs_dir": f"cases/{case}/onnx", "smart_inputs_dir": f"cases/{case}/smart",
            "frontend": "KPipeline z with official-model English callback" if use_mixed else "misaki ZHG2P(version='1.1')",
        }
        dump(dest / "fixture.json", info)
        rows.append(info)
        print(f"{case}: L={l}, {label} official row {l-1}, ps={phonemes}", flush=True)
    dump(out / ("manifest.json" if use_mixed else "manifest-zh.json"), rows)
    packages = ["misaki", "cn2an", "jieba", "pypinyin", "pypinyin-dict", "numpy"]
    if use_mixed:
        packages += ["kokoro", "torch", "spacy", "en-core-web-sm"]
    dump(out / ("versions.json" if use_mixed else "versions-zh.json"),
         dict((name, md.version(name)) for name in packages))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--zh-only", action="store_true", help="Use the independent quiet Mandarin branch only")
    parser.add_argument("--out-dir", type=Path, default=HERE)
    args = parser.parse_args()
    prepare(not args.zh_only, args.out_dir)
