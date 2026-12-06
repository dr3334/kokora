"""Merge on-device timing and export matching 24 kHz WAV files."""
import json
import math
import statistics
import struct
import wave
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = HERE / "evidence"
PREVIOUS = HERE.parent / "android-mnn-community/evidence"
ENGINES = {"smart": "CPU＋NPU", "mnn": "社区 MNN", "sherpa": "sherpa-onnx"}
WAV_TAGS = {"smart": "hybrid", "mnn": "mnn", "sherpa": "sherpa-onnx"}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def export_wave(source, dest, count):
    values = [v for v, in struct.iter_unpack("<f", source.read_bytes())]
    if len(values) != count or not all(map(math.isfinite, values)) or not any(values):
        raise ValueError(f"Invalid audio evidence: {source}")
    with wave.open(str(dest), "wb") as out:
        out.setparams((1, 2, 24000, 0, "NONE", "not compressed"))
        out.writeframes(struct.pack(f"<{count}h", *(round(max(-1., min(v, 1.)) * 32767.) for v in values)))
    with wave.open(str(dest), "rb") as inp:
        if (inp.getframerate(), inp.getnchannels(), inp.getsampwidth(), inp.getnframes()) != (24000, 1, 2, count):
            raise ValueError(f"Invalid WAV header: {dest}")


def main():
    previous = read_json(PREVIOUS / "summary.json")
    sherpa = read_json(DATA / "sherpa-hot.json")
    cold = {e: read_json(DATA / f"{e}-wall.json") for e in ENGINES}
    report = {
        "device": previous["device"], "platform": previous["platform"], "abi": previous["abi"],
        "affinity": previous["affinity"], "threads": previous["threads"],
        "hot_boundary": "resident model, prepared phonemes to waveform; 6 samples per case",
        "wall_boundary": "fresh model init to first raw PCM file close; 3 starts per case; excludes ADB and PCM16 export",
        "cases": {},
    }
    md = ["# Titan_1：三种后端的真机数据与音频", "",
          "4 个 CPU 线程、CPU 4–7、相同音素与 af_heart；音频为 24 kHz 单声道 PCM16。", "",
          "## 热推理 p50 / p95（ms）", "",
          "| 音频时长 | CPU＋NPU | 社区 MNN | sherpa-onnx |", "|---|---:|---:|---:|"]
    wall = ["## 启动模型到音频写完：wall-clock 中位数（ms）", "",
            "| 音频时长 | CPU＋NPU | 社区 MNN | sherpa-onnx |", "|---|---:|---:|---:|"]
    wav = ["## 同句对听", "", "| 音频时长 | CPU＋NPU | 社区 MNN | sherpa-onnx |", "|---|---|---|---|"]
    audio = DATA / "audio"
    audio.mkdir(exist_ok=True)
    inventory = []
    for case, result in previous["cases"].items():
        count = result["smart"]["samples"]
        duration = f"{count / 24000:.3f} s"
        hot_cells, wall_cells, audio_cells = [], [], []
        row = {}
        for e, label in ENGINES.items():
            stats = dict(sherpa[case] if e == "sherpa" else result[e])
            if stats["samples"] != count or stats["n"] != 6 or len(cold[e][case]) != 3:
                raise ValueError(f"Nonmatching evidence for {case}/{e}")
            stats["wall_samples_ms"] = cold[e][case]
            stats["wall_p50_ms"] = statistics.median(cold[e][case])
            file = f"{case}-{WAV_TAGS[e]}.wav"
            stats["wav"] = f"audio/{file}"
            export_wave((DATA if e == "sherpa" else PREVIOUS) / f"{e}-{case}.f32", audio / file, count)
            inventory.append(audio / file)
            hot_cells.append(f'{stats["p50_ms"]:.0f} / {stats["p95_ms"]:.0f}')
            wall_cells.append(f'{stats["wall_p50_ms"]:.0f}')
            audio_cells.append(f"[{label} WAV](audio/{file})")
            row[e] = stats
        report["cases"][case] = row
        for table, cells in ((md, hot_cells), (wall, wall_cells), (wav, audio_cells)):
            table.append("| " + " | ".join([duration, *cells]) + " |")
    (DATA / "summary.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    with zipfile.ZipFile(DATA / "titan1-kokoro-wav.zip", "w", zipfile.ZIP_DEFLATED) as archive:
        for file in inventory:
            archive.write(file, file.name)
    md += ["", *wall, "", *wav, "", "[下载全部 WAV](titan1-kokoro-wav.zip) · [原始统计](summary.json)", ""]
    (DATA / "RESULTS.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
