"""Build two continuous stress streams from the existing labeled WAVs (not new samples)."""

import json
from pathlib import Path
import wave

HERE = Path(__file__).resolve().parent
BASE = HERE.parent / "zipformer-titan1-cpu" / "fixtures"
OUT = HERE / "fixtures"
RATE = 16000


def main():
    OUT.mkdir(exist_ok=True)
    row = {}
    order = ["aishell1-test", "librispeech-test-clean", "librispeech-test-other"]
    for split in order:
        row[split] = []
    for line in (BASE / "refs.tsv").read_text(encoding="utf-8").splitlines():
        name, split, label = line.split("\t")
        row[split].append((name, label))

    records = {}
    gap = bytes(2 * (RATE // 5))
    for variant in range(2):
        segments = [row[split][i + variant * 5] for i in range(5) for split in order]
        pcm, offsets, next_sample, ref = [], [], 0, []
        for name, label in segments:
            with wave.open(str(BASE / name), "rb") as src:
                if (src.getnchannels(), src.getsampwidth(), src.getframerate()) != (1, 2, RATE):
                    raise ValueError(f"Unsupported format: {name}")
                audio = src.readframes(src.getnframes())
            offsets.append({"wav": name, "text": label, "start_sample": next_sample, "pcm_samples": len(audio)//2})
            ref.append(label)
            pcm.append(audio)
            next_sample += len(audio)//2 + len(gap)//2
        dest = f"stress-{variant+1}.wav"
        with wave.open(str(OUT / dest), "wb") as f:
            f.setparams((1, 2, RATE, 0, "NONE", "not compressed"))
            f.writeframes(gap.join(pcm))
        samples = next_sample - len(gap)//2
        records[f"mixed-precision/{dest}"] = {
            "samples": samples, "seconds": samples / RATE, "ref": " ".join(ref), "segments": offsets
        }
    (OUT / "stress.json").write_text(json.dumps(records, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print({wav: x["seconds"] for wav, x in records.items()})


if __name__ == "__main__":
    main()
