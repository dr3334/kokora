"""Prepare a narrow FP16 candidate from the already verified ncnn FP32 runner and assets."""

import argparse
import os
from pathlib import Path


HERE = Path(__file__).resolve().parent
BASELINE = HERE.parents[1] / "zipformer-titan1-alt" / "ncnn"
MODEL = BASELINE / "package" / "model"
PARAM = "encoder_jit_trace-pnnx.ncnn.param"
CONVS = {"conv_128": "127", "conv_129": "133", "conv_130": "139"}


def patch_encoder(source, convs):
    magic, counts, *layers = source.splitlines()
    n_layer, n_blob = map(int, counts.split())
    if magic != "7767517" or len(layers) != n_layer:
        raise ValueError("Unexpected ncnn text graph header")
    emitted = [magic, f"{n_layer + len(convs)} {n_blob + len(convs)}"]
    seen = set()
    for layer in layers:
        fields = layer.split()
        name = fields[1]
        offset = 4 + int(fields[2]) + int(fields[3])
        if any(token.startswith("31=") for token in fields[offset:]):
            raise ValueError(f"Won't overwrite existing mask: {name}")
        if name not in convs:
            emitted.append(f"{layer} 31=3")
            continue
        if fields[:1] != ["Convolution"] or fields[2:4] != ["1", "1"] or fields[5] != convs[name] or name in seen:
            raise ValueError(f"Unrecognized frontend convolution: {name}")
        seen.add(name)
        half = f"mix_half_{name}"
        fields[5] = half
        # No SGEMM or Winograd: select direct FP16 multiply-accumulate.
        emitted.append(" ".join([*fields, "31=96"]))
        # The pinned ncnn's per-layer masks alone don't widen a preceding half blob.
        emitted.append(f"Cast mix_cast_{name} 1 1 {half} {convs[name]} 0=2 1=1 31=3")
    if seen != set(convs):
        raise ValueError(f"Missing frontend convolutions: {set(convs) - seen}")
    return "\n".join(emitted) + "\n"


def substitute_once(text, old, new):
    if text.count(old) != 1:
        raise ValueError(f"Baseline runner anchor no longer unique: {old}")
    return text.replace(old, new, 1)


def runner_source():
    src = (BASELINE / "recognize.cc").read_text(encoding="utf-8")
    src = '#include "precision_probe.h"\n' + src
    src = substitute_once(src, '    cfg.decoder_config.method = "greedy_search";',
                          '    ConfigureMixedEncoder(m.encoder_opt);\n    cfg.decoder_config.method = "greedy_search";')
    return substitute_once(src, '    const double load_ms = milliseconds(Clock::now() - begin_load);',
                           '    const double load_ms = milliseconds(Clock::now() - begin_load);\n'
                           '    AuditMixedEncoder(recognizer.GetModel(), cfg.feat_config, inputs.front().pcm);')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--conv130', action='store_true')
    args = parser.parse_args()
    convs = {"conv_130": CONVS["conv_130"]} if args.conv130 else CONVS
    destination = HERE / ("package-conv130" if args.conv130 else "package") / "model"
    destination.mkdir(parents=True, exist_ok=True)
    for src in MODEL.iterdir():
        if src.name == PARAM:
            continue
        dst = destination / src.name
        if dst.exists():
            if not dst.samefile(src):
                raise ValueError(f"Unrelated previously staged file: {dst}")
        else:
            os.link(src, dst)
    dst = destination / PARAM
    if dst.exists() and dst.samefile(MODEL / PARAM):
        raise ValueError("Refusing to overwrite baseline encoder text through a hardlink")
    dst.write_text(patch_encoder((MODEL / PARAM).read_text(encoding="ascii"), convs), encoding="ascii")
    (HERE / "recognize.generated.cc").write_text(runner_source(), encoding="utf-8")


if __name__ == "__main__":
    main()
