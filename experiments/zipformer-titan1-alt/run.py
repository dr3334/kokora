"""Run two alternate Android CPU backends against the pinned Zipformer WAV protocol."""

import argparse
from contextlib import contextmanager
import json
from pathlib import Path
import re
import shlex
import subprocess

HERE = Path(__file__).resolve().parent
REMOTE = "/data/local/tmp/kokora-zipformer-titan1-cpu"
SAFE = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9_.+-]*")


class Device:
    def __init__(self, serial):
        self.serial = serial

    def adb(self, *args, **kw):
        return subprocess.run(["adb", "-s", self.serial, *map(str, args)], **kw)

    def shell(self, command):
        p = self.adb("shell", command, check=True, capture_output=True)
        return p.stdout.decode("utf-8")

    def verify(self):
        message = self.shell(
            "getprop ro.product.model; getprop ro.board.platform; getprop ro.build.version.sdk; "
            "getprop ro.product.cpu.abilist; taskset 80 grep Cpus_allowed_list /proc/self/status; "
            f"test -s {REMOTE}/zipformer_bench && test -s {REMOTE}/fast.list && test -s {REMOTE}/smoke.list"
        )
        info = message.splitlines()
        if info[:4] != ["Titan 1", "mt6897", "36", "arm64-v8a"] or info[-1].split()[-1] != "7":
            raise ValueError(f"Unexpected target: {info}")
        return info

    def free(self):
        return int(self.shell("df -k /data/local/tmp").splitlines()[-1].split()[3]) * 1024

    def temp(self):
        match = re.search(r"temperature:\s*(-?\d+)", self.shell("dumpsys battery"))
        return int(match[1]) / 10 if match else None

    @contextmanager
    def package(self, path, out, backend):
        required = (path / "recognize", path / "model")
        if not required[0].is_file() or not required[1].is_dir():
            raise FileNotFoundError(f"Invalid deployable package: {path}")
        dirs, files = [], []
        for p in sorted(path.rglob("*")):
            rel = p.relative_to(path)
            if any(not SAFE.fullmatch(x) or x in {".", ".."} for x in rel.parts) or p.is_symlink():
                raise ValueError(f"Unsafe package member: {p}")
            if rel.parts[0] not in {"recognize", "model", "lib"}:
                raise ValueError(f"Not a deployment file: {p}")
            if p.is_dir():
                dirs.append(rel.as_posix())
            elif p.is_file():
                files.append((p, rel.as_posix()))
        manifest = {rel: p.stat().st_size for p, rel in files}
        free = self.free()
        size = sum(manifest.values())
        if free < size + 24 * 1024**2:
            raise RuntimeError(f"Package {size} B would consume a 24 MiB reserve on device; free {free} B")
        stage = self.shell(f"mktemp -d /data/local/tmp/zipformer-{backend}.XXXXXXXX").strip()
        prefix = f"/data/local/tmp/zipformer-{backend}."
        if not stage.startswith(prefix) or not re.fullmatch(r"[a-zA-Z0-9]{8}", stage[len(prefix):]):
            raise RuntimeError(f"Unexpected staging path: {stage}")
        try:
            self.shell(f"chmod 700 {stage}")
            roots = sorted({str(Path(s).parts[0]) for s in manifest})
            for name in roots:
                self.adb("push", str(path / name), stage + "/", check=True, capture_output=True)
            actual = [int(x) for x in self.shell("stat -c %s " + " ".join(
                shlex.quote(f"{stage}/{rel}") for rel in manifest)).splitlines()]
            if actual != list(manifest.values()):
                raise ValueError(f"Remote file sizes do not match deployable files: {actual}")
            self.shell(f"chmod 700 {stage}/recognize")
            evidence = dict(backend=backend, staging_dir=stage, free_before_bytes=free,
                            package_total_bytes=size, files=manifest)
            (out / f"{backend}-deployment.json").write_text(json.dumps(evidence, indent=2) + "\n", encoding="utf-8")
            yield stage
        finally:
            # Only unlink exactly the files from this package in our fresh, validated directory.
            self.shell("rm -f -- " + " ".join(shlex.quote(f"{stage}/{rel}") for _, rel in files))
            for rel in sorted(dirs, key=lambda x: -x.count("/")):
                self.shell(f"if [ -d {shlex.quote(f'{stage}/{rel}')} ]; then rmdir {shlex.quote(f'{stage}/{rel}')}; fi")
            self.shell(f"rmdir {stage}")
            if (out / f"{backend}-deployment.json").is_file():
                (out / f"{backend}-released.json").write_text(
                    json.dumps({"staging_dir": stage, "free_after_bytes": self.free()}, indent=2) + "\n", encoding="utf-8"
                )


def run_block(device, out, backend, index, argv, stage=None, smoke=False):
    name = f"{backend}-{'smoke' if smoke else f'{index:02}'}"
    raw, err, meta = (out / f"{name}{s}" for s in (".jsonl", ".stderr", ".json"))
    args = shlex.join(["taskset", "80", *argv])
    lib = f"{stage}/lib" if stage else "./lib"
    command = f"cd {REMOTE} && LD_LIBRARY_PATH={lib} {args}"
    before = device.temp()
    print(f"{name}: battery {before} C", flush=True)
    with raw.open("xb") as r, err.open("xb") as e:
        proc = device.adb("shell", command, stdout=r, stderr=e)
    meta.write_text(json.dumps({"backend": backend, "index": index, "smoke": smoke,
                                "exit_code": proc.returncode, "command": command,
                                "battery_before_c": before, "battery_after_c": device.temp()}, indent=2) + "\n",
                    encoding="utf-8")
    if proc.returncode:
        print(err.read_text(encoding="utf-8", errors="replace"))
        proc.check_returncode()
    rows = [json.loads(x) for x in raw.read_text(encoding="utf-8").splitlines()]
    waves = [r for r in rows if r["kind"] == "wav"]
    if not rows or rows[0]["kind"] != "load" or rows[-1]["kind"] != "memory":
        raise ValueError(f"Incomplete output: {raw}")
    count = 1 if smoke else 72
    if len(waves) != count or (smoke and (waves[0]["samples"] != 160850 or not waves[0]["text"])):
        raise ValueError(f"Benchmark did not finish expected WAVs: {raw}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--serial", required=True)
    p.add_argument("--action", required=True, choices=("before", "after", "ncnn", "mnn"))
    p.add_argument("--package", type=Path)
    p.add_argument("--out", type=Path, default=HERE / "run-01")
    args = p.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    device = Device(args.serial)
    info = device.verify()
    (out / "device.txt").write_text("\n".join(info) + "\n", encoding="utf-8")

    if args.action in ("before", "after"):
        order = ("fp32", "ort-int8") if args.action == "before" else ("ort-int8", "fp32")
        for backend in order:
            suffix = ".int8" if backend == "ort-int8" else ""
            run_block(device, out, backend, 1 if args.action == "before" else 2, [
                "./zipformer_bench", f"model/encoder-epoch-99-avg-1{suffix}.onnx",
                "model/decoder-epoch-99-avg-1.onnx",
                f"model/joiner-epoch-99-avg-1{suffix}.onnx", "model/tokens.txt", "1", "fast.list", "2", "2", "fast",
            ])
        return

    path = args.package or HERE / args.action / "package"
    with device.package(path, out, args.action) as stage:
        common = [f"{stage}/recognize", f"{stage}/model"]
        run_block(device, out, args.action, 0, [*common, "smoke.list", "1", "1", "0"], stage, True)
        for i in (1, 2):
            run_block(device, out, args.action, i, [*common, "fast.list", "1", "2", "2"], stage)


if __name__ == "__main__":
    main()
