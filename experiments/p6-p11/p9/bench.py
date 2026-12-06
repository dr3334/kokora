"""Run only isolated P9 experiments on a leased Titan 1 (no production deploy)."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import shlex
import subprocess
import wave

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
P0 = ROOT / "experiments/p0-ort-offline-20261206"
BASE = "/data/local/tmp/kokora.p0p5.V3IhLD"
FRAMES = (32, 33, 65, 66, 128, 129, 200, 201)
HOST_ARCHIVES = {
    32: ROOT / "vocoder/bucket32-fold/late.dla",
    65: ROOT / "waveopt/release65/wave.dla",
    128: ROOT / "vocoder/bucket128-fold/late.dla",
    200: ROOT / "vocoder/bucket200-fold-fp16io/late.dla",
}


def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def span(values):
    return {"n": len(values), "p50": float(np.median(values)), "p95": float(np.percentile(values, 95))}


def checksum(path):
    with path.open("rb") as handle:
        return {"bytes": path.stat().st_size, "sha256": hashlib.file_digest(handle, "sha256").hexdigest()}


def port_info(cap):
    half = cap >= 160
    dtype = "float16" if half else "float32"
    ts = 120 * cap + 1
    inputs = [[1, 512, 2 * cap], [1, 22, ts], [1, 128], [1, 140 * cap + 3]]
    pcm = cap in (48, 65)
    output = [1, 1, ts - 1, 5] if pcm else [1, 22, ts]
    itemsize = 2 if half else 4
    return {
        "D": cap, "dtype": dtype, "layout": "pcm" if pcm else "spectrum",
        "inputs": inputs, "output": output,
        "input_bytes": itemsize * sum(math.prod(i) for i in inputs),
        "output_bytes": itemsize * math.prod(output),
    }


def infer(rows, case):
    want = {201: [147, 106]}.get(case, [case])
    out = [it for it in rows if it.get("iteration", -1) >= 0]
    for item in out:
        assert [s["frames"] for s in item["segments"]] == want, item
        assert item["samples"] == sum(want) * 600, item
        assert item["npu_runs"] == len(want), item
        caps = [int(re.fullmatch(r"generator_(\d+)\.dla", n["archive"])[1]) for n in item["neuron"]]
        shape = [port_info(cap) for cap in caps]
        assert all(cap >= n for cap, n in zip(caps, want, strict=True)), (caps, want)
        assert item["input_bytes"] == sum(i["input_bytes"] for i in shape), (shape, item)
        assert item["output_bytes"] == sum(i["output_bytes"] for i in shape), (shape, item)
    return out


def wav_pcm(file):
    samples = np.fromfile(file, dtype="<f4").astype(np.float64)
    assert samples.size and np.isfinite(samples).all()
    pcm = np.rint(np.clip(samples, -1.0, 1.0) * 32767).astype("<i2")
    with wave.open(str(file.with_suffix(".wav")), "wb") as outfile:
        outfile.setparams((1, 2, 24000, 0, "NONE", "not compressed"))
        outfile.writeframes(pcm.tobytes())
    return samples, pcm


def quality(audio, ref):
    signal, pcm = wav_pcm(audio)
    old, prior = wav_pcm(ref)
    item = dict(samples=signal.size, seconds=signal.size / 24000,
                comparison_samples=old.size, peak=float(np.max(np.abs(signal))),
                waveform_over_full_scale=int(np.count_nonzero(np.abs(signal) > 1)),
                pcm_saturated=int(np.count_nonzero(np.abs(pcm.astype(np.int32)) >= 32767)),
                float_bitwise=audio.read_bytes() == ref.read_bytes(), pcm_bitwise=pcm.tobytes() == prior.tobytes())
    if len(signal) == len(old):
        err = np.linalg.norm(signal - old)
        item["snr_db"] = None if err == 0 else float(20 * np.log10(np.linalg.norm(old) / err))
    return item


class Device:
    def __init__(self, output, old, serial):
        assert re.fullmatch(r"/data/local/tmp/kokora\.p0p5\.[A-Za-z0-9]+", old)
        self.output, self.old, self.offline = output, old, old + "/offline"
        self.adb = ["adb", "-s", serial] if serial else ["adb"]
        self.counter = 0

    def adb_cmd(self, *parts, record=False):
        args = [*self.adb, *map(str, parts)]
        if record:
            with (self.output / "commands.jsonl").open("a", encoding="utf-8") as file:
                file.write(json.dumps(args, ensure_ascii=False) + "\n")
        return subprocess.check_output(args, stderr=subprocess.STDOUT, encoding="utf-8", errors="replace", timeout=180).strip()

    def shell(self, command):
        return self.adb_cmd("shell", "-T", command, record=True)

    def collect(self, command, log):
        try:
            text = self.shell(command)
        except subprocess.CalledProcessError as exc:
            log.write_text(exc.output + "\n", encoding="utf-8")
            raise
        log.write_text(text + "\n", encoding="utf-8")
        return [json.loads(line) for line in text.splitlines() if line.startswith("{")]

    def temperatures(self):
        text = self.shell("dumpsys battery | grep temperature")
        return float(re.search(r"temperature:\s*(-?\d+)", text)[1]) / 10

    def peak(self, path):
        text = path.read_text(encoding="utf-8")
        m = re.search(r"(?:Max RSS \(KiB\):|maxresident\(k\)|Maximum resident set size[^:\n]*:)\s*(\d+)", text)
        if not m:
            m = re.search(r"(\d+)maxresident", text)
        if not m:
            raise ValueError("Cannot parse P9 device time -v peak RSS: " + text.splitlines()[-3:].__repr__())
        return int(m[1])

    def setup(self):
        assert self.shell("getprop ro.board.platform") == "mt6897"
        self.remote = self.shell("mktemp -d /data/local/tmp/kokora.p9.XXXXXX")
        assert re.fullmatch(r"/data/local/tmp/kokora\.p9\.[A-Za-z0-9]+", self.remote)
        links = ["native", "smart-verified.onnx", "libonnxruntime.so", *[f"generator_{c}.dla" for c in HOST_ARCHIVES]]
        cmd = " && ".join(
            f"ln -s {self.offline}/{name} {self.remote}/{name}" for name in links
        )
        self.shell(cmd)
        return self.remote

    def clean(self):
        if getattr(self, "remote", None) and re.fullmatch(r"/data/local/tmp/kokora\.p9\.[A-Za-z0-9]+", self.remote):
            self.shell(f"rm -r -- {self.remote}")

    def pull(self, device_path, host_path):
        self.adb_cmd("pull", device_path, host_path, record=True)

    def push(self, host_path, file_name):
        self.adb_cmd("push", host_path, self.remote + "/" + file_name, record=True)

    def path(self, case, mode="smart"):
        return f"{self.old}/boundaries/{'smart' if mode == 'smart' else 'bucket'}-edge{case}"

    def common(self, model, mode, timing=True):
        env = ["LD_LIBRARY_PATH=.",
               f"KOKORA_VOICE={self.old}/af_heart.bin"]
        if timing:
            env += ["KOKORA_TIMING=1"]
        if model:
            env += [f"KOKORA_USE_ORT={model}"]
        return f"cd {self.remote} && /system/bin/time -v " + shlex.join(["env", *env, "taskset", "f0", "./native", mode])

    def once(self, model, case, n, warm, log_name, pcm):
        stdout = self.output / (log_name + ".log")
        cmd = self.common(model, "smart") + " " + shlex.join([self.path(case), "out.f32", str(n), str(warm), "4"])
        temp0 = self.temperatures()
        rows = self.collect(cmd, stdout)
        temp1 = self.temperatures()
        hot = infer(rows, case)
        assert len(hot) == n, (case, len(hot))
        if pcm is not None:
            self.pull(self.remote + "/out.f32", pcm)
        return hot, {"before_degC": temp0, "after_degC": temp1, "peak_rss_KiB": self.peak(stdout),
                     "init_ms": rows[0]["init_ms"], "log": stdout.name}


def summary(rows, runs):
    first = rows[0]
    seconds = first["samples"] / 24000
    return {
        "hot_ms": span([a["ms"] for a in rows]), "run_sync_ms": span([a["npu_ms"] for a in rows]),
        "rtf_p50": float(np.median([a["ms"] for a in rows]) / 1000 / seconds),
        "samples": first["samples"], "audio_s": seconds, "npu_runs": first["npu_runs"],
        "peak_rss_KiB": max(a["peak_rss_KiB"] for a in runs), "runs": runs,
        "input_bytes": first["input_bytes"], "output_bytes": first["output_bytes"],
        "shapes": [port_info(int(re.fullmatch(r"generator_(\d+)\.dla", n["archive"])[1])) for n in first["neuron"]],
        "actual_frames": [s["frames"] for s in first["segments"]],
    }


def baseline(dev):
    evidence = dev.output
    model = "./smart-verified.onnx"
    result, all_rows = {}, {}
    inputs = evidence / "inputs"
    inputs.mkdir()
    for case in FRAMES:
        dev.pull(dev.path(case), inputs / f"d{case}")
        dev.pull(dev.path(case, "cpu"), inputs / f"cpu{case}")
    dev.pull(dev.old + "/boundaries/fixtures.json", evidence / "fixtures.json")
    for i in range(2):
        for case in FRAMES if i == 0 else reversed(FRAMES):
            sample = evidence / f"smart-d{case}.f32" if i == 1 else None
            rows, run = dev.once(model, case, 15, 2, f"hot-{i}-d{case}", sample)
            group, meta = all_rows.setdefault(case, ([], []))
            group.extend(rows)
            meta.append(run)
            print(f"P9 baseline {i} d={case}, n={len(group)}", flush=True)
    dev.push(ROOT / "models/kokoro-v1.0/onnx/model.onnx", "cpu.onnx")
    jobs = evidence / "cpu.tsv"
    jobs.write_bytes("".join(f"{dev.path(case, 'cpu')}\tcpu-d{case}.f32\n" for case in FRAMES).encode("utf-8"))
    dev.push(jobs, "cpu.tsv")
    dev.collect(dev.common(None, "cpu", False) + " @cpu.tsv - 1 0 4", evidence / "cpu-waves.log")
    for i, case in enumerate(FRAMES):
        dev.pull(f"{dev.remote}/cpu-d{case}.f32", evidence / f"cpu-d{case}.f32")
        dev.pull(f"{dev.offline}/offline-check-{i+4}.f32", evidence / f"p0-d{case}.f32")
        group, meta = all_rows[case]
        s = summary(group, meta)
        a = evidence / f"smart-d{case}.f32"
        s["segment_onnx_inputs"] = [
            {"input_ids": [1, seg["end"] - seg["begin"] + 2], "style": [1, 256], "speed": [1]}
            for seg in group[0]["segments"]
        ]
        s["vs_cpu"] = quality(a, evidence / f"cpu-d{case}.f32")
        s["vs_verified_P0"] = quality(a, evidence / f"p0-d{case}.f32")
        assert s["vs_verified_P0"]["float_bitwise"], s
        result[str(case)] = s
    write_json(evidence / "summary.json", result)
    checks = {
        "smart-verified.onnx": checksum(P0 / "smart-optimized.onnx"),
        "native": checksum(P0 / "kokora"),
        "cpu.onnx": checksum(ROOT / "models/kokoro-v1.0/onnx/model.onnx"),
        **{f"generator_{c}.dla": checksum(file) for c, file in HOST_ARCHIVES.items()},
    }
    device_hashes = dict(
        (filename, digest)
        for digest, filename in (line.split() for line in dev.shell(
            f"cd {dev.remote} && sha256sum native smart-verified.onnx cpu.onnx generator_*.dla"
        ).splitlines())
    )
    write_json(evidence / "checksums.json", {"host": checks, "device_sha256": device_hashes})
    assert {name: item["sha256"] for name, item in checks.items()} == device_hashes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", default=BASE)
    parser.add_argument("--serial")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True)
    dev = Device(args.output, args.base, args.serial)
    try:
        dev.setup()
        baseline(dev)
    finally:
        dev.clean()


if __name__ == "__main__":
    main()
