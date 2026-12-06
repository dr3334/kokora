"""Synthesize the prepared four-turn bilingual dialogue on Titan_1."""
import argparse
import base64
import json
import math
import re
import shlex
import struct
import subprocess
import tempfile
import wave
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
BUILD = HERE / "build"
OUT = HERE / "evidence"
RATE = 24000
MNN = HERE.parent / "android-mnn-community/build"
MNN_LIB = MNN / "sdk/mnn_3.6.2_android_armv7_armv8_cpu_opencl_vulkan/arm64-v8a"
SHERPA = HERE.parent / "android-three-backends/build"
SHERPA_LIB = SHERPA / "sherpa-onnx-v2.0.3-android-aarch64-termux-shared/lib"
PUBLISHED = Path(r"\\wsl.localhost\Ubuntu-22.04\home\dr\kokoro-backends\models\community-kokoro-v1.0-MNN\model.mnn")
NAMES = {"smart": "CPU＋NPU 混合版", "mnn": "社区 MNN（CPU）", "sherpa": "sherpa-onnx（CPU）"}


def json_read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def json_write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def export_dialogue(engine, turns, rows, gap_ms):
    pcm = bytearray()
    pad = b"\x00\x00" * (gap_ms * RATE // 1000)
    info = []
    for i, turn in enumerate(turns):
        path = OUT / f"{engine}-{turn['folder']}.f32"
        samples = [v for v, in struct.iter_unpack("<f", path.read_bytes())]
        if len(samples) != rows[i]["samples"] or not samples or not all(map(math.isfinite, samples)) or not any(samples):
            raise ValueError(f"Invalid audio: {path}")
        if i:
            pcm.extend(pad)
        pcm.extend(struct.pack(f"<{len(samples)}h", *(round(max(-1., min(s, 1.)) * 32767) for s in samples)))
        info.append({**rows[i], "speaker": turn["speaker"], "text": turn["text"],
                     "seconds": len(samples) / RATE,
                     "clipped": sum(abs(s) >= 1 for s in samples)})
    name = f"dialogue-{engine}.wav"
    with wave.open(str(OUT / name), "wb") as out:
        out.setparams((1, 2, RATE, 0, "NONE", "not compressed"))
        out.writeframes(pcm)
    with wave.open(str(OUT / name), "rb") as out:
        if (out.getframerate(), out.getsampwidth(), out.getnchannels(), out.getnframes()) != (RATE, 2, 1, len(pcm) // 2):
            raise ValueError(f"Invalid combined WAV: {name}")
    return name, len(pcm) / 2 / RATE, info


def report(fixture):
    timings = {e: json_read(OUT / f"{e}-result.json") for e in NAMES if (OUT / f"{e}-result.json").exists()}
    json_write(OUT / "summary.json", {**fixture, "conditions": {
        "device": "Titan_1 (MT6897, arm64-v8a)", "affinity": "f0", "threads": 4,
        "wall": "new model session to last per-turn float32 PCM file finalized; no model transfer, G2P, or host PCM16 assembly",
    }, "engines": timings})
    if len(timings) == len(NAMES):
        with zipfile.ZipFile(OUT / "dialogue-three-backends.zip", "w", zipfile.ZIP_DEFLATED) as archive:
            for result in timings.values():
                file = result["wav"]
                archive.write(OUT / file, file)
            archive.write(OUT / "summary.json", "summary.json")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("engine", nargs="?", default="all", choices=("all", *NAMES))
    a = parser.parse_args()
    fixture = json_read(BUILD / "fixture.json")
    turns = fixture["turns"]
    deploy = json_read(PROJECT / "hybrid/build/deployment-smart.json")
    smart = deploy["remote"]
    if deploy["mode"] != "smart" or not re.fullmatch(r"/data/local/tmp/kokora\.demo\.[A-Za-z0-9]+", smart):
        raise ValueError("Expected the installed smart deployment")
    adb = ["adb", "-s", deploy["serial"]]

    def run(*args, stdin=subprocess.DEVNULL):
        result = subprocess.run([*adb, *map(str, args)], stdin=stdin, capture_output=True,
                                text=True, encoding="utf-8", errors="replace", timeout=360)
        if result.returncode:
            raise RuntimeError(f"adb exit {result.returncode}:\n{result.stdout}\n{result.stderr}")
        return result.stdout + result.stderr

    def shell(cmd, stdin=subprocess.DEVNULL):
        return run("shell", "-T", cmd, stdin=stdin)

    if shell("getprop ro.board.platform").strip() != "mt6897":
        raise RuntimeError("Wrong Android target")
    OUT.mkdir(exist_ok=True)
    remote = shell("mktemp -d /data/local/tmp/kokora.dialogue.XXXXXX").strip()
    if not re.fullmatch(r"/data/local/tmp/kokora\.dialogue\.[A-Za-z0-9]+", remote):
        raise RuntimeError("Invalid scratch directory")

    def push(source, dest):
        run("push", source, f"{remote}/{dest}")

    try:
        engines = tuple(NAMES) if a.engine == "all" else (a.engine,)
        if any(e != "sherpa" for e in engines):
            for turn in turns:
                push(BUILD / turn["folder"], turn["folder"])
        with tempfile.TemporaryDirectory() as td:
            for engine in engines:
                manifest = Path(td) / f"{engine}.tsv"
                remote_manifest = f"{remote}/{manifest.name}"
                if engine == "sherpa":
                    lines = [f"{fixture['speed']}\t{t['speaker']}\t{t['phonemes']}\t{remote}/{t['folder']}.f32\n"
                             for t in turns]
                else:
                    lines = [f"{remote}/{t['folder']}\t{remote}/{t['folder']}.f32\n" for t in turns]
                manifest.write_bytes("".join(lines).encode("utf-8"))
                push(manifest, manifest.name)
                if engine == "smart":
                    args = ["taskset", "f0", "./kokora", "smart", f"@{remote_manifest}", "-", "1", "0", "4"]
                    log = shell(f"cd {smart} && unset KOKORA_VOICE KOKORA_EXPORT_PARTS && {{ time -p env LD_LIBRARY_PATH=. {shlex.join(args)}; }} 2>&1")
                    match = re.search(r"^real\s+([\d.]+)", log, flags=re.M)
                    if not match:
                        raise RuntimeError(f"Missing Android wall clock:\n{log}")
                    wall = 1000 * float(match[1])
                else:
                    model = PUBLISHED if engine == "mnn" else BUILD / "dialogue-sherpa.onnx"
                    if model.stat().st_size != (347727808 if engine == "mnn" else fixture["model_bytes"]):
                        raise ValueError("Unexpected model size")
                    if engine == "mnn":
                        files = (MNN / "mnn_kokoro", MNN_LIB / "libMNN.so",
                                 MNN_LIB / "libMNN_Express.so", MNN_LIB / "libc++_shared.so")
                        tail = ["-", "1", "0", "4"]
                    else:
                        files = (SHERPA / "sherpa_kokoro", SHERPA_LIB / "libsherpa-onnx-c-api.so",
                                 SHERPA_LIB / "libonnxruntime.so", SHERPA / "libc++_shared.so",
                                 BUILD / "voices.bin", BUILD / "tokens.txt")
                        tail = ["voices.bin", "tokens.txt", "4", "--dialogue"]
                    shell(f"mkdir {remote}/{engine}")
                    for file in files:
                        push(file, f"{engine}/{file.name}")
                    shell(f"chmod +x {remote}/{engine}/{files[0].name}")
                    args = ["taskset", "f0", "./" + files[0].name, str(model.stat().st_size),
                            remote_manifest, *tail]
                    with tempfile.TemporaryFile(dir=BUILD) as transport, model.open("rb") as source:
                        for block in iter(lambda: source.read(3 * 1024 * 1024), b""):
                            transport.write(base64.b64encode(block))
                        transport.seek(0)
                        print(f"{engine}: loading model onto Titan_1 (not timed)", flush=True)
                        log = shell(f"cd {remote}/{engine} && base64 -d | LD_LIBRARY_PATH=. {shlex.join(args)}",
                                    stdin=transport)
                    if engine == "mnn":
                        wall = next(json.loads(line)["dialogue_wall_ms"] for line in log.splitlines()
                                    if line.startswith('{"dialogue_wall_ms":'))
                    else:
                        wall = [json.loads(line)["wall_ms"] for line in log.splitlines()
                                if line.startswith("{") and '"wall_ms"' in line][-1]
                (OUT / f"{engine}.log").write_text(log, encoding="utf-8")
                events = [json.loads(line) for line in log.splitlines() if line.startswith("{")]
                rows = [event for event in events if event.get("iteration") == 0]
                if [row["job"] for row in rows] != list(range(len(turns))):
                    raise RuntimeError(f"Unexpected turn events: {rows}")
                for turn in turns:
                    stem = turn["folder"]
                    run("pull", f"{remote}/{stem}.f32", OUT / f"{engine}-{stem}.f32")
                wav, seconds, clips = export_dialogue(engine, turns, rows, fixture["gap_ms"])
                result = {"wav": wav, "seconds": seconds, "wall_ms": wall,
                          "synth_ms": sum(row["ms"] for row in rows),
                          "model_init_ms": [e["init_ms"] for e in events if "init_ms" in e],
                          "turns": clips}
                json_write(OUT / f"{engine}-result.json", result)
                report(fixture)
                print(f"{engine}: {seconds:.3f} s WAV; {result['synth_ms']:.1f} ms synth; {wall:.1f} ms wall", flush=True)
    finally:
        shell(f"rm -r -- {remote}")


if __name__ == "__main__":
    main()
