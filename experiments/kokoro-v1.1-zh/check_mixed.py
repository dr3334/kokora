"""Add a mixed-Mandarin/English quality smoke on a completed v1.1 device stage."""
from pathlib import Path
import argparse
import json
import re

import numpy as np

from verify_np7 import Device, HERE, compare, dump, route, sound


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("--serial")
    a = p.parse_args()
    run = a.run.resolve()
    if not run.is_relative_to(HERE):
        p.error("Run must be within the isolated experiment")
    recorded = json.loads((run / "results.json").read_text(encoding="utf-8"))
    if not recorded.get("p12_compatibility"):
        raise ValueError("Wait for the main experiment to finish")
    remote = (run / "device-path.txt").read_text(encoding="utf-8").strip()
    if not re.fullmatch(r"/data/local/tmp/kokora\.zh11\.[A-Za-z0-9]{6}", remote):
        raise ValueError("Unexpected device stage")
    out = run / "mixed-smoke"
    out.mkdir(exist_ok=False)
    device = Device(a.serial, out)
    device.remote = remote
    fixture = HERE / "fixtures/cases/mixed_short"
    info = json.loads((fixture / "fixture.json").read_text(encoding="utf-8"))
    device.shell(f"mkdir {remote}/mixed-short")
    for name in ("input_ids.bin", "cuts.bin", "speed.bin", "voice.bin"):
        device.call("push", fixture / "smart" / name, f"{remote}/mixed-short/{name}")
    report = {"fixture": info}
    audio = []
    for arm, graph in (("cpu", "cpu-optimized.onnx"), ("npu", "optimized.onnx")):
        stem = f"mixed-{arm}"
        raw, rss, temps = device.in_dir(
            ["./kokora", "smart", "mixed-short", stem + ".f32", "1", "0", "4"], stem,
            ["KOKORA_TIMING=1", f"KOKORA_USE_ORT={graph}"],
        )
        trial, = (r for r in raw if r.get("iteration") == 0)
        segments, archives = route(trial, cpu=arm == "cpu")
        if segments != [[0, info["phoneme_length"], 122]]:
            raise ValueError(f"Unexpected mixed output length {segments}")
        report[arm] = dict(segments=segments, archives=archives, battery_deg_c=temps,
                           peak_rss_kib=rss)
        waveform = np.frombuffer(device.audio(stem), dtype="<f4")
        sound(out / f"{stem}.wav", waveform)
        audio.append(waveform)
    report["quality"] = compare(*audio, [122])
    dump(out / "result.json", report)


if __name__ == "__main__":
    main()
