"""Verify actual host artifacts and summarize static comparisons, no ADB."""
from collections import Counter
import json
from pathlib import Path
import re
import numpy as np
from host import H, ROOT, Q, EVIDENCE, MODELS, session, save
from package import STAGE, STATIC

def load(p):
    return json.loads(Path(p).read_text(encoding="utf-8-sig"))

def main():
    manifests = load(STATIC / "device-cases.json")
    cpu = session(str(STAGE / "cpu.onnx"))
    d = STAGE / "inputs/test0"
    x = {"input_ids": np.fromfile(d/"input_ids.bin", "<i8").reshape(1,-1),
         "style": np.fromfile(d/"style.bin", "<f4").reshape(1,256),
         "speed": np.fromfile(d/"speed.bin", "<f4")}
    a = cpu.run(["waveform"], x)[0].reshape(-1)
    with np.load(Q/"corpus/test0/ref.npz") as g:
        ref = g["wave"].reshape(-1)
    if a.size != manifests[0]["samples"] or not np.isfinite(a).all() or not np.array_equal(a, ref):
        raise AssertionError((a.shape, ref.shape, float(np.max(np.abs(a-ref)))))
    plans = {
        "float": ROOT/"vocoder/bucket-fold/compile.log",
        "strict": Q/"reciprocal-strict.compile.log",
        "strict_recal": STATIC/"strict_recal.compile.log",
        "mixed": STATIC/"mixed.compile.log",
    }
    plan_rows = {}
    for tag, path in plans.items():
        raw = path.read_text(encoding="utf-8-sig", errors="replace").replace(chr(0), "")
        # Preserve the final hardware-target summary, not the earlier pre-legalization print.
        match = re.findall(r"^\s*[├└]\s+(EDPA_[0-9_]+|MDLA_[0-9_]+|NVM|CPU|MVPU_[0-9_]+)\s*$",raw,re.M)
        if not match:
            raise ValueError(f"No final-plan target rows: {path}")
        plan_rows[tag] = {"path": path.relative_to(ROOT).as_posix(), "status": "compiled",
                          "final_targets_ordered": match, "final_target_counts": dict(Counter(match)),
                          "memory_lines": [s.strip() for s in raw.splitlines() if re.search("DRAM|model size|Network Size", s, re.I)][-12:]}
    q = load(EVIDENCE/"qparams.json")
    for tag in ("strict", "strict_recal"):
        d = q[tag]
        if d["kernel_audit"]["activation_outputs"] != {"INT8": 2542} or d["kernel_audit"]["affines"] != {"FULLY_CONNECTED:INT8":48,"CONV_2D:INT8":51,"TRANSPOSE_CONV:INT8":2}:
            raise ValueError((tag, d["kernel_audit"]["activation_outputs"], d["kernel_audit"]["affines"]))
    unchanged = {}
    for g in ("noise6", "noise12"):
        var = lambda typ: q[f"{g}_{typ}"]["quantized_tensors"]
        unchanged[g] = var("old") == var("recal")
    t = load(EVIDENCE/"dev0-activations.json")
    sample = {}
    for niche in ("strict", "strict_recal"):
        selected = [j for j in t[niche]["taps"] if j["topological_fp32_op"] in (12, 254, 255, 257, 267, 270, 274, 275, 329, 331)]
        sample[niche] = selected
    dev = load(EVIDENCE/"dev.json")
    save(STATIC/"verification.json", {"packaged_cpu_host_reference_exact": True, "host_cpu_samples": a.size,
         "execution_plans": plan_rows, "mixed_old_vs_recal_all_qparams_exact": unchanged,
         "early_probe": sample, "host_dev_end_to_end_snr_by_variant":
             {k: {c: r["waveform"]["snr_db"] for c, r in v.items()} for k,v in dev.items()}})
    print("Host CPU original fixture bitwise equal; strict audits and compiler plan checked.")

if __name__ == "__main__":
    main()
