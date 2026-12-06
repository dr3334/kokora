"""Compare dense float32-le cut outputs; summarize a resident dla_run log."""
import argparse
import json
from pathlib import Path
import re

import numpy as np


def compare(actual, expected):
    a, e = (np.fromfile(p, "<f4").astype("float64") for p in (actual, expected))
    if a.shape != e.shape or a.size == 0:
        raise ValueError(f"empty/mismatched shapes: {a.shape} vs {e.shape}")
    if not np.isfinite(a).all() or not np.isfinite(e).all():
        raise ValueError("non-finite data")
    d = a - e
    denom = np.linalg.norm(a) * np.linalg.norm(e)
    rms = np.sqrt(np.mean(d*d))
    ref_rms = np.sqrt(np.mean(e*e))
    return dict(elements=int(a.size), mae=np.mean(np.abs(d)), max_abs=np.max(np.abs(d)),
                rmse=rms, reference_rms=ref_rms, relative_rmse=rms/ref_rms if ref_rms else None,
                cosine=float(a@e/denom) if denom else None)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for arg in ("actual","expected","log"):
        ap.add_argument(arg,type=Path)
    args = ap.parse_args()
    s = args.log.read_text(encoding="utf-8-sig")
    times = [float(m) for m in re.findall(r"^sample=\d+ run_ms=([\d.]+)", s, re.M)]
    report = compare(args.actual,args.expected)
    report.update(measured_runs=len(times), load_ms=float(re.search(r"session_load_ms=([\d.]+)",s)[1]),
                  median_ms=np.median(times), p95_ms=np.percentile(times,95))
    print(json.dumps(report,indent=2,allow_nan=False))
