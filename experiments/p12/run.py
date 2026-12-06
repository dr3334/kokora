"""Run a balanced four-arm process-cold P12 comparison on Titan 1."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import re
import shlex
import subprocess
import wave

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
EXP = ROOT / "experiments"
P0 = EXP / "p0-ort-offline-20261206"
PREV = EXP / "p6-p11"
REUSE = "/data/local/tmp/kokora.p0p5.V3IhLD/offline"
ARMS = {
    "baseline": (),
    "mmap": ("--ort-mmap", "verified.ort"),
    "stream": ("--stream-pcm",),
    "both": ("--ort-mmap", "verified.ort", "--stream-pcm"),
}
# Each arm occupies each position once per cycle; all 12 immediate precedences occur once.
ORDER = [
    ("baseline", "mmap", "both", "stream"),
    ("mmap", "stream", "baseline", "both"),
    ("stream", "both", "mmap", "baseline"),
    ("both", "baseline", "stream", "mmap"),
]


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def dump(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def synth(input_dir, dest, flags=()):
    return shlex.join(["env", "LD_LIBRARY_PATH=.", "KOKORA_VOICE=./af_heart.bin",
                       "taskset", "f0", "./p12-synth", input_dir, dest, "verified.onnx", *flags])


def pcm16(a):
    if not len(a) or not np.isfinite(a).all():
        raise ValueError("Invalid PCM reference")
    return np.rint(np.clip(a, -1, 1) * 32767).astype("<i2").tobytes()


def quant(values):
    return dict(p50=float(np.median(values)), p95=float(np.percentile(values, 95)))


def parse_trial(line, arm, fallback=False):
    z = json.loads(line)
    use_mmap = "--ort-mmap" in ARMS[arm]
    use_stream = "--stream-pcm" in ARMS[arm]
    assert z["mmap_requested"] == use_mmap and z["stream"] == use_stream, z
    assert z["backend"] == ("ort_mmap" if use_mmap and not fallback else "onnx"), z
    assert z["fallback"] == fallback, z
    assert z["peak_rss_kib"] > 0 and z["cold_to_ready_ms"] >= z["session_ms"], z
    assert 0 < z["request_first_pcm_ms"] <= z["request_last_pcm_ms"], z
    assert z["cold_to_ready_ms"] <= z["cold_first_pcm_ms"] <= z["cold_last_pcm_ms"], z
    assert abs(z["cold_first_pcm_ms"] - z["cold_to_ready_ms"] - z["request_first_pcm_ms"]) < .004, z
    return z


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dest", type=Path, required=True)
    p.add_argument("--serial")
    p.add_argument("--rounds", type=int, default=32)
    p.add_argument("--smoke", action="store_true", help="Only exercised options, fallback, and route checks")
    a = p.parse_args()
    if a.rounds < 32 or a.rounds % len(ORDER):
        p.error("rounds must be a multiple of four and at least 32")
    out = a.dest.resolve()
    binary = HERE / "build/p12-synth"
    if not binary.is_file():
        p.error("build p12-synth with experiments/p12/build.ps1 first")
    out.mkdir(parents=True, exist_ok=False)
    adb = ["adb", "-s", a.serial] if a.serial else ["adb"]

    def call(*args, timeout=150):
        argv = [*adb, *map(str, args)]
        with (out / "commands.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(argv) + "\n")
        proc = subprocess.run(argv, capture_output=True, encoding="utf-8", errors="replace", timeout=timeout)
        return proc

    def complete(proc):
        if proc.returncode:
            raise RuntimeError(f"{proc.args!r}: {proc.returncode}\n{proc.stdout[-4000:]}\n{proc.stderr[-4000:]}")
        return proc.stdout

    def shell(cmd):
        return complete(call("shell", "-T", cmd))

    def device_file(cmd, dest):
        complete(call("pull", "-q", cmd, dest))

    device = shell("getprop ro.product.model; getprop ro.board.platform; getprop ro.hardware; getprop ro.build.version.sdk")
    if device.splitlines()[1] != "mt6897":
        raise RuntimeError(device)
    (out / "device.txt").write_text(device, encoding="utf-8")
    remote = shell("mktemp -d /data/local/tmp/kokora.p12.XXXXXX").strip()
    if not re.fullmatch(r"/data/local/tmp/kokora\.p12\.[A-Za-z0-9]+", remote):
        raise ValueError(remote)
    start = f"cd {remote} && "
    files = {
        "p12-synth": (binary, None),
        "p0-cli": (P0 / "kokora", f"{REUSE}/native"),
        "verified.onnx": (P0 / "smart-optimized.onnx", f"{REUSE}/smart-verified.onnx"),
        "verified.ort": (PREV / "p10/smart-lab.ort", None),
        "libonnxruntime.so": (ROOT / "hybrid/build/jni/arm64-v8a/libonnxruntime.so", f"{REUSE}/libonnxruntime.so"),
        "af_heart.bin": (ROOT / "models/kokoro-v1.0/voices/af_heart.bin", f"{REUSE}/../af_heart.bin"),
    }
    archives = {
        32: "vocoder/bucket32-fold/late.dla", 65: "waveopt/release65/wave.dla",
        128: "vocoder/bucket128-fold/late.dla", 200: "vocoder/bucket200-fold-fp16io/late.dla",
    }
    for cap, path in archives.items():
        name = f"generator_{cap}.dla"
        files[name] = (ROOT / path, f"{REUSE}/{name}")
    manifest = {}
    try:
        for name, (path, previous) in files.items():
            checksum = sha(path)
            prior = shell(f"if test -f {shlex.quote(previous)}; then sha256sum {shlex.quote(previous)}; fi").split() if previous else []
            linked = bool(prior and prior[0] == checksum)
            if linked:
                shell(start + shlex.join(["ln", "-s", previous, name]))
            else:
                complete(call("push", "-q", path, f"{remote}/{name}"))
                actual = shell(start + shlex.join(["sha256sum", name])).split()[0]
                assert actual == checksum, ("device checksum", name)
            manifest[name] = dict(source=str(path.relative_to(ROOT)), bytes=path.stat().st_size,
                                  sha256=checksum, reused_read_only=previous if linked else None)
        dump(out / "manifest.json", manifest)
        execute = ["p12-synth"] + ([] if manifest["p0-cli"]["reused_read_only"] else ["p0-cli"])
        shell(start + shlex.join(["chmod", "700", *execute]))

        fixture = PREV / "p11/device-abccba/fixture"
        fixture_ref = PREV / "p11/device-abccba/fixture.json"
        (out / "fixture.json").write_bytes(fixture_ref.read_bytes())
        complete(call("push", "-q", fixture, remote + "/"))
        orig = "env LD_LIBRARY_PATH=. KOKORA_USE_ORT=./verified.onnx KOKORA_VOICE=./af_heart.bin taskset f0 ./p0-cli smart fixture reference.f32 1 0 4"
        (out / "p0-reference.log").write_text(shell(start + orig), encoding="utf-8")
        device_file(remote + "/reference.f32", out / "p0-reference.f32")
        ref = np.fromfile(out / "p0-reference.f32", "<f4")
        ref_pcm = pcm16(ref)
        (out / "p0-reference.pcm16").write_bytes(ref_pcm)
        complete(call("push", "-q", out / "p0-reference.pcm16", remote + "/reference.pcm16"))

        def probe(name, input_dir, arm, flags=None, fallback=False, expected_cap=None):
            argv = ARMS[arm] if flags is None else flags
            pr = call("shell", "-T", start + synth(input_dir, name, argv))
            (out / f"{name}.log").write_text(pr.stdout + pr.stderr, encoding="utf-8")
            z = parse_trial(complete(pr).strip(), arm, fallback)
            if expected_cap:
                assert [s["archive"] for s in z["parts"]] == [f"generator_{expected_cap}.dla"]
            return z

        compare = "cmp -s reference.f32 {tag}.f32 && cmp -s reference.pcm16 {tag}.pcm16"
        checks = {}
        for arm in ARMS:
            tag = "smoke-" + arm
            checks[arm] = probe(tag, "fixture", arm)
            shell(start + compare.format(tag=tag))
        for name, flags in (
            ("fallback-missing", ("--ort-mmap","missing.ort","--stream-pcm")),
            ("fallback-bad-header", ("--ort-mmap","verified.onnx","--stream-pcm")),
        ):
            checks[name] = probe(name, "fixture", "both", flags, fallback=True)
            shell(start + compare.format(tag=name))
        # Exercise an ORTM header that still fails Session validation, without mutating a model.
        shell(start + "printf '\\000\\000\\000\\000ORTM' > invalid.ort")
        checks["fallback-invalid-ortm"] = probe("fallback-invalid-ortm", "fixture", "both",
                                              ("--ort-mmap","invalid.ort","--stream-pcm"), fallback=True)
        shell(start + compare.format(tag="fallback-invalid-ortm"))
        for d, cap in ((26,32),(65,65),(92,128),(146,200)):
            case=f"d{d}"
            complete(call("push", "-q", ROOT / "waveopt/inputs" / case, remote + "/"))
            left=probe(case+"-base",case,"baseline",expected_cap=cap)
            right=probe(case+"-both",case,"both",expected_cap=cap)
            shell(start + f"cmp -s {case}-base.f32 {case}-both.f32 && cmp -s {case}-base.pcm16 {case}-both.pcm16")
            checks[case] = {"onnx":left,"both":right,"bit_exact":True}
        dump(out / "smoke.json", checks)
        print("Smoke passed: independent flags, three mmap fallback cases, expected four archives", flush=True)
        if a.smoke:
            return

        by=defaultdict(list)
        scripts=out / "blocks"
        scripts.mkdir()
        for block in range(a.rounds // len(ORDER)):
            lines = ["set -eu", f"cd {remote}"]
            expected=[]
            for idx, order in enumerate(ORDER):
                rnd=block*len(ORDER)+idx
                for arm in order:
                    tag="sample-"+arm
                    header=dict(round=rnd,arm=arm)
                    lines.extend([
                        f"echo {shlex.quote(json.dumps(header,separators=(',',':')))}",
                        'cat /sys/class/power_supply/battery/temp',
                        synth("fixture",tag,ARMS[arm]),
                        compare.format(tag=tag),
                        'echo exact',
                    ])
                    expected.append(header)
            name=f"block-{block:02}"
            script=scripts/(name+".sh")
            script.write_text("\n".join(lines)+"\n",encoding="ascii",newline="\n")
            complete(call("push","-q",script,f"{remote}/{script.name}"))
            pr=call("shell","-T",shlex.join(["sh",f"{remote}/{script.name}"]))
            (out / (name+".jsonl")).write_text(pr.stdout,encoding="utf-8")
            (out / (name+".stderr.log")).write_text(pr.stderr,encoding="utf-8")
            rows=complete(pr).splitlines()
            assert len(rows)==len(expected)*4, rows[-8:]
            for j, want in enumerate(expected):
                header,temp,payload,exact=rows[j*4:j*4+4]
                assert json.loads(header)==want and exact=="exact", (header,exact)
                z=parse_trial(payload,want["arm"])
                z["battery_temp_c"]=int(temp)/10
                z["round"]=want["round"]
                z["f32_bit_exact"]=True
                z["pcm16_bit_exact"]=True
                assert z["samples"]==len(ref) and z["npu_runs"]==2
                assert z["parts"]==checks["baseline"]["parts"]
                by[want["arm"]].append(z)
            dump(out / "samples.json",by)
            print(f"{name} validated, n={len(by['baseline'])}/arm",flush=True)

        summary={}
        for arm, rows in by.items():
            assert len(rows)==a.rounds
            fields=("session_ms","cold_to_ready_ms","cold_first_pcm_ms","cold_last_pcm_ms",
                    "request_first_pcm_ms","request_last_pcm_ms","request_first_segment_ms",
                    "request_render_done_ms","peak_rss_kib","pss_kib","npu_ms")
            summary[arm]=dict(n=len(rows),**{k:quant([row[k] for row in rows]) for k in fields})
            summary[arm].update(
                max_rss_kib=max(r["peak_rss_kib"] for r in rows),
                temp_c=[min(r["battery_temp_c"] for r in rows),max(r["battery_temp_c"] for r in rows)],
                parts=rows[0]["parts"], samples=len(ref), duration_s=len(ref)/24000,
                float_clipped=int(np.count_nonzero(np.abs(ref)>1)), pcm16_bit_exact=True, f32_bit_exact=True,
                npu_runs=rows[0]["npu_runs"], interface_bytes=rows[0]["input_bytes"]+rows[0]["output_bytes"],
            )
            for ext in ("f32","pcm16"):
                device_file(f"{remote}/sample-{arm}.{ext}",out/f"{arm}.{ext}")
            with wave.open(str(out/f"{arm}.wav"),"wb") as f:
                f.setparams((1,2,24000,0,"NONE","not compressed"))
                f.writeframes((out/f"{arm}.pcm16").read_bytes())
            assert (out/f"{arm}.pcm16").read_bytes()==ref_pcm
        dump(out / "summary.json",summary)
    finally:
        shell(shlex.join(["rm","-r","--",remote]) + f" && test ! -e {remote}")


if __name__=="__main__":
    main()
