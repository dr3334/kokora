"""Compare four-bucket v1.1 NP7, matched CPU, and optional P12 on Titan 1."""
import argparse
import json
from pathlib import Path
import re
import shlex
import subprocess
import wave

import numpy as np

from build_np7 import CAPS, HERE, ROOT, dump


def quant(values):
    return {f"p{q}": float(np.percentile(values, q)) for q in (50, 95)}


def pcm16(x):
    return np.rint(np.clip(x, -1, 1) * 32767).astype("<i2")


def sound(path, x):
    with wave.open(str(path), "wb") as f:
        f.setparams((1, 2, 24000, 0, "NONE", "not compressed"))
        f.writeframes(pcm16(x).tobytes())


def compare(cpu, npu, cuts):
    if cpu.shape != npu.shape or not len(cpu):
        raise ValueError("CPU and NPU sample counts must match")
    if not (np.isfinite(cpu).all() and np.isfinite(npu).all()):
        raise ValueError("Nonfinite float output")
    count = 0
    parts = []
    for frames in cuts:
        end = count + frames * 600
        x = cpu[count:end].astype(np.float64)
        eps = x - npu[count:end]
        noise = eps @ eps
        signal = x @ x
        parts.append(dict(frames=frames, snr_db=float(10 * np.log10(signal / noise)) if noise else None))
        count = end
    if count != len(cpu):
        raise ValueError("Incomplete segments")
    x = cpu.astype(np.float64)
    eps = x - npu
    noise = eps @ eps
    result = {
        "samples": len(x), "audio_s": len(x) / 24000, "parts": parts,
        "snr_db": float(10 * np.log10((x @ x) / noise)) if noise else None,
        "cpu_peak": float(np.max(np.abs(x))), "npu_peak": float(np.max(np.abs(npu))),
        "cpu_out_of_range": int(np.count_nonzero(np.abs(x) > 1)),
        "npu_out_of_range": int(np.count_nonzero(np.abs(npu) > 1)),
        "npu_pcm_full_scale_samples": int(np.count_nonzero(np.abs(pcm16(npu)) == 32767)),
        "pcm16_identical": bool(np.array_equal(pcm16(cpu), pcm16(npu))),
    }
    result["passes"] = (result["cpu_out_of_range"] == result["npu_out_of_range"] == 0
                        and result["npu_pcm_full_scale_samples"] == 0
                        and all(p["snr_db"] is None or p["snr_db"] >= 35 for p in parts))
    return result


class Device:
    def __init__(self, serial, out):
        self.adb = ["adb"] + (["-s", serial] if serial else [])
        self.out = out

    def call(self, *args, name=None):
        argv = [*self.adb, *map(str, args)]
        with (self.out / "commands.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(argv) + "\n")
        p = subprocess.run(argv, capture_output=True, encoding="utf-8", errors="replace", timeout=600)
        if name:
            (self.out / f"{name}.log").write_text(p.stdout + p.stderr, encoding="utf-8")
        if p.returncode:
            raise RuntimeError(f"{argv!r}: {p.stderr[-4500:]} {p.stdout[-2000:]}")
        return p.stdout, p.stderr

    def shell(self, cmd, name=None):
        return self.call("shell", cmd, name=name)

    def stage(self, build, loaded, want_p12):
        self.remote = self.shell("mktemp -d /data/local/tmp/kokora.zh11.XXXXXX")[0].strip()
        if not re.fullmatch(r"/data/local/tmp/kokora\.zh11\.[A-Za-z0-9]{6}", self.remote):
            raise RuntimeError("Unexpected isolated device directory")
        (self.out / "device-path.txt").write_text(self.remote + "\n", encoding="utf-8")
        files = [
            (ROOT / "experiments/p0-ort-offline-20261206/kokora", "kokora"),
            (ROOT / "hybrid/build/jni/arm64-v8a/libonnxruntime.so", "libonnxruntime.so"),
            (build / "smart.onnx", "smart.onnx"),
            (build / "cpu-smart.onnx", "cpu-smart.onnx"),
            *((build / f"generator_{cap}.dla", f"generator_{cap}.dla") for cap in CAPS),
        ]
        if want_p12:
            files += [(ROOT / "experiments/p6-p11/build/lab", "lab"),
                      (ROOT / "experiments/p12/build/p12-synth", "p12-synth")]
        for source, dest in files:
            self.call("push", source, f"{self.remote}/{dest}")
        self.shell(f"cd {self.remote} && chmod 700 kokora" + (" lab p12-synth" if want_p12 else ""))
        for case, fixture in loaded:
            self.shell(f"mkdir {self.remote}/{case}")
            for name in ("input_ids.bin", "cuts.bin", "speed.bin", "voice.bin"):
                self.call("push", fixture / name, f"{self.remote}/{case}/{name}")

    def in_dir(self, args, name, env=()):
        command = shlex.join(["/system/bin/time", "-v", "env", "LD_LIBRARY_PATH=.", *env, "taskset", "f0", *args])
        temp = "cat /sys/class/power_supply/battery/temp"
        text, stderr = self.shell(f"cd {self.remote} || exit $?; echo before=$({temp}); "
                                 f"{command}; rc=$?; echo after=$({temp}); exit $rc", name=name)
        rows = [json.loads(line) for line in text.splitlines() if line.startswith("{")]
        rss = int(re.search(r"Max RSS \(KiB\):\s*(\d+)", stderr + text)[1])
        temps = [float(re.search(rf"{k}=(-?\d+)", text)[1]) / 10 for k in ("before", "after")]
        return rows, rss, temps

    def audio(self, name, suffix="f32"):
        f = f"{name}.{suffix}"
        self.call("pull", f"{self.remote}/{f}", self.out / f)
        return (self.out / f).read_bytes()


def route(row, cpu=False):
    parts = [[s["begin"], s["end"], s["frames"]] for s in row["segments"]]
    archives = [e["archive"] for e in row["neuron"]]
    expected = [] if cpu else [f"generator_{next(c for c in CAPS if c >= d)}.dla" for _, _, d in parts]
    if archives != expected or row["npu_runs"] != len(expected):
        raise RuntimeError(f"Unexpected device route: {archives}, expected {expected}")
    return parts, archives


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--build", required=True, type=Path)
    p.add_argument("--cases", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--serial")
    p.add_argument("--reuse", type=Path, help="Reuse the new stage after a completed smoke with identical cases")
    p.add_argument("--reps", type=int, default=30, help="Per arm; split into reverse-order blocks")
    p.add_argument("--p12-case", help="Also verify ORT mmap, original-cut streaming and ONNX fallback on this case")
    a = p.parse_args()
    metadata = json.loads(a.cases.read_text(encoding="utf-8"))
    loaded = [(name, (HERE / data["smart"]).resolve()) for name, data in metadata.items()]
    for name, src in loaded:
        if not re.fullmatch(r"[a-z][a-z0-9_-]*", name) or not src.is_relative_to(HERE):
            raise ValueError(f"Invalid case: {name} {src}")
    if not loaded or a.reps < 2 or a.reps % 2 or a.p12_case and a.p12_case not in metadata:
        p.error("Provide named cases and an even --reps >=2")
    out = a.out.resolve()
    build = a.build.resolve()
    if not out.is_relative_to(HERE) or not build.is_relative_to(HERE):
        p.error("Results must be isolated under the v1.1 experiment")
    out.mkdir(parents=True, exist_ok=False)
    dump(out / "cases.json", metadata)
    d = Device(a.serial, out)
    identity = d.shell("getprop ro.product.model; getprop ro.board.platform; getprop ro.build.fingerprint; "
                       "ls -l /vendor/lib64/libneuron_runtime.7.so", name="device")[0]
    if identity.splitlines()[:2] != ["Titan 1", "mt6897"]:
        raise RuntimeError(f"Unexpected device: {identity}")
    first = loaded[0][0]
    if a.reuse:
        prior = a.reuse.resolve()
        if not prior.is_relative_to(HERE) or a.p12_case:
            p.error("Reuse an isolated completed run; verify P12 when first staging")
        prev = json.loads((prior / "results.json").read_text(encoding="utf-8"))
        if (not all("quality" in e for e in prev["cases"].values()) or
                metadata != json.loads((prior / "cases.json").read_text(encoding="utf-8")) or
                str(build) != (prior / "build-path.txt").read_text(encoding="utf-8").strip()):
            raise ValueError("Cannot reuse an incomplete or different candidate")
        d.remote = (prior / "device-path.txt").read_text(encoding="utf-8").strip()
        if not re.fullmatch(r"/data/local/tmp/kokora\.zh11\.[A-Za-z0-9]{6}", d.remote):
            raise ValueError("Unexpected device stage")
        d.shell(f"cd {d.remote} && test -s optimized.onnx && test -s cpu-optimized.onnx")
        (out / "device-path.txt").write_text(d.remote + "\n", encoding="utf-8")
    else:
        d.stage(build, loaded, bool(a.p12_case))
        d.in_dir(["./kokora", "smart", first, "export-npu.f32", "1", "0", "4"], "export-onnx",
                 ["KOKORA_EXPORT_ORT=optimized.onnx"])
        # Optimize the matched CPU graph on the same device and ORT.
        d.shell(f"cd {d.remote} && mv smart.onnx npu-source.onnx && ln -s cpu-smart.onnx smart.onnx")
        d.in_dir(["./kokora", "smart", first, "export-cpu.f32", "1", "0", "4"], "export-cpu",
                 ["KOKORA_EXPORT_ORT=cpu-optimized.onnx"])
    (out / "build-path.txt").write_text(str(build) + "\n", encoding="utf-8")
    results = {"cases": {}, "reps_per_arm": a.reps}
    order = [(name, arm) for name, _ in loaded for arm in ("cpu", "npu")]
    for block, sequence in enumerate((order, reversed(order))):
        for name, arm in sequence:
            print(f"block {block}: {name} {arm}", flush=True)
            base = f"{name}-{arm}-{block}"
            model = "cpu-optimized.onnx" if arm == "cpu" else "optimized.onnx"
            log, rss, temperatures = d.in_dir(
                ["./kokora", "smart", name, base + ".f32", str(a.reps // 2), "2", "4"], base,
                ["KOKORA_TIMING=1", f"KOKORA_USE_ORT={model}"],
            )
            samples = [x for x in log if x.get("iteration", -1) >= 0]
            if len(samples) != a.reps // 2:
                raise RuntimeError("Unexpected hot sample count")
            expected = route(samples[0], arm == "cpu")
            if any(route(x, arm == "cpu") != expected for x in samples):
                raise RuntimeError("Route changed within a block")
            r = results["cases"].setdefault(name, {}).setdefault(arm, {"runs": []})
            r["runs"].append(dict(log=base + ".log", peak_rss_kib=rss, battery_deg_c=temperatures,
                                  segments=expected[0], archives=expected[1], samples=samples))
            if block:
                audio = d.audio(base)
                if audio != (out / f"{name}-{arm}-0.f32").read_bytes():
                    raise RuntimeError("FP32 is not repeatable across benchmark blocks")
            else:
                d.audio(base)
            dump(out / "results.json", results)
    for name, rec in results["cases"].items():
        cpu, npu = (rec[arm]["runs"][0]["segments"] for arm in ("cpu", "npu"))
        if cpu != npu:
            raise RuntimeError(f"CPU and NPU boundaries differ in {name}")
        audio = [np.fromfile(out / f"{name}-{arm}-0.f32", dtype="<f4") for arm in ("cpu", "npu")]
        for arm, samples in zip(("cpu", "npu"), audio, strict=True):
            sound(out / f"{name}-{arm}.wav", samples)
            runs = rec[arm]["runs"]
            metrics = [x for r in runs for x in r["samples"]]
            rec[arm].update(ms=quant([x["ms"] for x in metrics]), neuron_ms=quant([x["npu_ms"] for x in metrics]),
                            peak_rss_kib=max(r["peak_rss_kib"] for r in runs),
                            rtf=quant([x["ms"] * 24 / len(samples) for x in metrics]))
        rec["quality"] = compare(*audio, [s[2] for s in npu])
    dump(out / "results.json", results)
    if a.p12_case:
        name = a.p12_case
        d.shell(f"cd {d.remote} && rm smart.onnx && ln -s npu-source.onnx smart.onnx")
        d.in_dir(["./lab", "smart", first, "export-ort.f32", "1", "0", "4"], "export-ort",
                 ["KLAB_ORT_EXPORT=1", "KOKORA_EXPORT_ORT=optimized.ort"])
        p12 = {}
        output = (out / f"{name}-npu-0.f32").read_bytes()
        for arm, flags, backend in [
            ("baseline", [], "onnx"),
            ("both", ["--ort-mmap", "optimized.ort", "--stream-pcm"], "ort_mmap"),
            ("fallback", ["--ort-mmap", "missing.ort", "--stream-pcm"], "onnx"),
        ]:
            log, _, battery = d.in_dir(["./p12-synth", name, "p12-" + arm, "optimized.onnx", *flags],
                                       "p12-" + arm, [f"KOKORA_VOICE={name}/voice.bin"])
            result, = log
            assert result["backend"] == backend and result["fallback"] == (arm == "fallback"), result
            assert d.audio("p12-" + arm) == output, result
            assert d.audio("p12-" + arm, "pcm16") == pcm16(np.frombuffer(output, dtype="<f4")).tobytes()
            route0 = results["cases"][name]["npu"]["runs"][0]
            assert [[s["begin"], s["end"], s["frames"]] for s in result["parts"]] == route0["segments"]
            assert [s["archive"] for s in result["parts"]] == route0["archives"]
            p12[arm] = dict(result, battery_deg_c=battery, fp32_and_pcm16_identical=True)
        results["p12_compatibility"] = p12
        dump(out / "results.json", results)
        d.call("pull", f"{d.remote}/optimized.ort", build / "optimized.ort")
    if not a.reuse:
        d.call("pull", f"{d.remote}/optimized.onnx", build / "optimized.onnx")
    print(f"Results: {out / 'results.json'}")


if __name__ == "__main__":
    main()
