"""Check paired Titan 1 voice samples with local SenseVoice and a fixed RMS gate."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import wave

import numpy as np

HERE = Path(__file__).resolve().parent
FAST = HERE.parent
sys.path.insert(0, str(FAST.parent))
from check_asr import edit_distance, normalize
from verify_np7 import dump, sound

WINDOW_MS = 5
GATE_DBFS = -40
PAUSE_MS = 400
ASR = ["wsl", "-d", "Ubuntu-22.04", "--", "env", "OMP_NUM_THREADS=1", "OPENBLAS_NUM_THREADS=1",
       "taskset", "-c", "0", "bash", "/mnt/d/sensevoice/run-sensevoice.sh"]


def levels(x):
    if not np.isfinite(x).all():
        raise ValueError("Nonfinite audio")
    rms = np.sqrt(np.mean(x.reshape(-1, 24 * WINDOW_MS) ** 2, axis=1))
    active = np.flatnonzero(rms >= 10 ** (GATE_DBFS / 20))
    if not active.size:
        raise ValueError("No active audio")
    gaps = (np.diff(active) - 1) * WINDOW_MS
    pauses = [{"start_ms": int(active[i] + 1) * WINDOW_MS, "duration_ms": int(gaps[i])}
              for i in np.flatnonzero(gaps >= PAUSE_MS)]
    return dict(audio_s=x.size / 24000, peak=float(np.max(np.abs(x))),
                leading_ms=int(active[0]) * WINDOW_MS,
                trailing_ms=int(rms.size - active[-1] - 1) * WINDOW_MS,
                internal_pauses=pauses)


def read_audio(name, mode, folder=None):
    if mode == "cpu":
        x = np.fromfile(FAST / "reference" / f"{name}-cpu.f32", "<f4")
        wav = HERE / f"{name}-cpu.wav"
        sound(wav, x)
    else:
        if folder is None:
            folder = FAST / "titan" / ("listen" if mode == "selected" else "voices")
        wav = folder.resolve() / f"{name}-fast.wav"
        with wave.open(str(wav), "rb") as f:
            if f.getparams()[:3] != (1, 2, 24000):
                raise ValueError(f"Expected mono PCM16 24 kHz: {wav}")
            x = np.frombuffer(f.readframes(f.getnframes()), "<i2").astype(np.float32) / 32767
    return wav, x


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["cpu", "fast", "selected"])
    parser.add_argument("--folder", type=Path, help="New bench.py --voices output; save audio.json beside WAVs")
    args = parser.parse_args()
    mode = args.mode
    if args.folder and mode == "cpu":
        parser.error("--folder is for NP7 WAVs")
    cases = json.loads((HERE / "cases.json").read_text(encoding="utf-8"))
    out = {}
    for name, case in cases.items():
        wav, x = read_audio(name, mode, args.folder)
        stats = levels(x)
        wsl_path = f"/mnt/{wav.drive[0].lower()}/{wav.as_posix()[3:]}"
        run = subprocess.run([*ASR, wsl_path], capture_output=True, timeout=90)
        if run.returncode or b"compute failed" in run.stderr:
            raise RuntimeError(f"{name}: {run.stderr[-500:]}")
        text = run.stdout.decode("utf-8").strip()
        ref = normalize(case["text"])
        edits = edit_distance(ref, normalize(text))
        out[name] = dict(reference=case["text"], decoded=text, character_edits=edits,
                         cer=edits / len(ref), **stats)
        print(name, text, edits, stats, flush=True)
    edits = sum(r["character_edits"] for r in out.values())
    count = sum(len(normalize(r["reference"])) for r in out.values())
    dump(args.folder / "audio.json" if args.folder else HERE / f"{mode}-audio.json",
         dict(mode=mode, window_ms=WINDOW_MS, gate_dbfs=GATE_DBFS, min_pause_ms=PAUSE_MS,
              asr=ASR, character_edits=edits, reference_characters=count, cer=edits / count, cases=out))


if __name__ == "__main__":
    main()
