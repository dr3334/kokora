"""Prepare a new Titan 1 NP7 deployment without replacing any previous stage."""
import argparse
import json
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory

FAST = Path(__file__).resolve().parent
ZH = FAST.parent
ROOT = ZH.parents[1]
BUILD = FAST / "build"
STATE = BUILD / "stage.txt"


def profile(voice):
    # Allow SMP on the long axes only for voices passing the waveform tests.
    return "fast" if voice in ("zm_010", "zm_050", "zf_094") else "guarded"


def adb(*argv):
    return subprocess.run(["adb", *map(str, argv)], stdout=subprocess.PIPE, check=True,
                          timeout=300, encoding="utf-8").stdout.strip()


def titan():
    identity = adb("shell", "getprop ro.product.model; getprop ro.board.platform; "
                   "test -r /vendor/lib64/libneuron_runtime.7.so")
    if identity.splitlines() != ["Titan 1", "mt6897"]:
        raise RuntimeError("This NP7 build requires the tested Titan 1 / MT6897 runtime")


def stage_path(path):
    if not re.fullmatch(r"/data/local/tmp/zh11\.fast\.[A-Za-z0-9]{6}", path):
        raise ValueError("Expected a new Titan 1 fast directory")
    return path


def install(with_bench):
    titan()
    caps = (32, 65, 128, 160, 200)
    remote = stage_path(adb("shell", "mktemp -d /data/local/tmp/zh11.fast.XXXXXX"))
    print(remote, flush=True)
    adb("shell", f"cd {remote} && mkdir fast")
    adb("push", BUILD/"stream", ROOT/"hybrid/build/jni/arm64-v8a/libonnxruntime.so", remote+"/")
    split = FAST / "slim/build/pipeline"
    adb("push", split/"prefix.onnx", split/"tail.onnx",
        *(BUILD/f"smp/generator_{d}.dla" for d in caps), remote+"/fast/")
    adb("push", ZH/"fixtures/buckets/d65/smart", remote+"/d65")
    cmd = f"cd {remote}/fast && LD_LIBRARY_PATH=.. taskset f0 ../stream"
    adb("shell", f"chmod 700 {remote}/stream")
    adb("shell", f"{cmd} export-pipe ../d65 initial 1")
    # Keep the arm64 packed data where ORT generated it; transform metadata only.
    with TemporaryDirectory(dir=BUILD) as td:
        tmp = Path(td)
        adb("pull", remote+"/fast/packed.onnx", tmp/"raw.onnx")
        for args in (
            [FAST/"clean_export.py", tmp/"raw.onnx", tmp/"clean.onnx"],
            [FAST/"slim/loop.py", "--source", tmp/"clean.onnx", "--out", tmp/"loop.onnx"],
            [FAST/"prime.py", tmp/"loop.onnx", tmp/"ready.onnx"],
        ):
            subprocess.run([sys.executable, "-B", *map(str, args)], check=True)
        adb("push", tmp/"ready.onnx", remote+"/fast/")
    adb("shell", f"{cmd} pipe ../d65 smoke 2 && cmp initial.f32 smoke.f32")
    base = ZH / "np7-official-gain"
    # Only the two large DLA archives differ. No duplicate prepacked weights.
    adb("shell", f"cd {remote}/fast && rm prefix.onnx packed.onnx && mkdir ../guarded && "
                 "ln ready.onnx packed.data tail.onnx generator_32.dla generator_65.dla "
                 "generator_128.dla ../guarded/")
    adb("push", BUILD/"safe/generator_160.dla", base/"generator_200.dla", remote+"/guarded/")
    if with_bench:
        adb("shell", f"mkdir {remote}/base")
        adb("push", base/"optimized.ort", *(base/f"generator_{c}.dla" for c in caps if c != 160),
            remote+"/base/")
        for file in (ZH/"titan-cases.json", FAST/"voices/cases.json"):
            for name, case in json.loads(file.read_text(encoding="utf-8")).items():
                if name != "d65":
                    adb("push", ZH/case["smart"], f"{remote}/{name}")
    STATE.write_text(remote + "\n")
    print(f"Verified: {remote}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bench", action="store_true", help="Also stage original .ort, four DLAs and fixtures")
    install(parser.parse_args().bench)
