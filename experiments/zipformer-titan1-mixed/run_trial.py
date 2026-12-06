"""Run an isolated alternate precision package on Titan_1, retaining the raw Android output."""

import argparse
import json
from pathlib import Path
import re
import shlex
import sys

HERE = Path(__file__).resolve().parent
ALT = HERE.parent / "zipformer-titan1-alt"
sys.path.insert(0, str(ALT))
from run import Device, REMOTE


def trial_command(stage, listing, warmups, encoder_memory=None, perf_path=None):
    environment = [f"LD_LIBRARY_PATH={stage}/lib"]
    if encoder_memory is not None:
        if encoder_memory not in ("normal", "low"):
            raise ValueError(f"Unknown encoder memory mode: {encoder_memory}")
        environment.append(f"KOKORA_ENCODER_MEMORY={encoder_memory}")
    argv = ["taskset", "80", f"{stage}/recognize", f"{stage}/model", listing, "1", "1", str(warmups)]
    if perf_path is not None:
        argv = ["simpleperf", "record", "-e", "task-clock", "-f", "2000", "-o", perf_path, "--", *argv]
    return f"cd {REMOTE} && " + " ".join(environment) + " " + shlex.join(argv)


def record_profile(device, stage, out, name, encoder_memory):
    prefix = out / f"{name}-profile"
    remote_data = f"{stage}/profile.data"
    command = trial_command(stage, "fast.list", 0, encoder_memory, remote_data)
    (out / f"{name}-profile.cmd").write_text(command + "\n", encoding="utf-8")
    try:
        with prefix.with_suffix(".jsonl").open("xb") as stdout, prefix.with_suffix(".log").open("xb") as stderr:
            rc = device.adb("shell", command, stdout=stdout, stderr=stderr)
        (out / f"{name}-profile.status.json").write_text(
            json.dumps({"exit_code": rc.returncode}) + "\n", encoding="utf-8")
        if rc.returncode == 0:
            device.adb("pull", remote_data, out / f"{name}.perf.data", check=True)
        else:
            print(f"Profile failed; see {prefix.with_suffix('.log')}", file=sys.stderr)
    finally:
        device.shell(f"rm -f -- {shlex.quote(remote_data)}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--serial", required=True)
    p.add_argument("--out", type=Path, default=HERE / "run-01")
    command = p.add_subparsers(dest="action", required=True)
    command.add_parser("prepare")
    trial = command.add_parser("run")
    trial.add_argument("--name", required=True)
    trial.add_argument("--package", type=Path, required=True)
    trial.add_argument("--block", type=int, choices=(1, 2, 3), default=1)
    trial.add_argument("--encoder-memory", choices=("normal", "low"))
    audit = trial.add_mutually_exclusive_group()
    audit.add_argument("--fp16-audit", action="store_true", help="verify ncnn FP16 boundaries in an untimed smoke")
    audit.add_argument("--mnn-fp16-audit", action="store_true", help="probe MNN physical half buffers in an untimed smoke")
    audit.add_argument("--simpleperf", action="store_true", help="record a separate 36-WAV execution profile after the timed run")
    trial.add_argument("--audit-layers", nargs="+", type=int, default=(128, 129, 130))
    args = p.parse_args()
    device = Device(args.serial)
    info = device.verify()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    (out / "device.txt").write_text("\n".join(info) + "\n", encoding="utf-8")
    stress = json.loads((HERE / "fixtures" / "stress.json").read_text(encoding="utf-8"))
    if args.action == "prepare":
        names = device.shell(f"cat {REMOTE}/fast.list").splitlines()
        if len(names) != 36 or any(not re.fullmatch(r"wav/[a-zA-Z0-9_-]+\.wav", f) for f in names):
            raise ValueError("The established 36-WAV list is missing or changed")
        (out / "trial.list").write_bytes(("\n".join([*names, *stress]) + "\n").encode("ascii"))
        dest = f"{REMOTE}/mixed-precision"
        device.shell(f"mkdir -p {dest}")
        files = [out / "trial.list", *(HERE / "fixtures" / Path(name).name for name in stress)]
        device.adb("push", *files, dest + "/", check=True)
        return
    if not re.fullmatch(r"[a-z0-9]+(?:-[a-z0-9]+)*", args.name):
        p.error("--name must be a lowercase dash-separated experiment name")
    name = out / f"{args.name}-{args.block:02}"
    raw, err, meta = (name.with_suffix(suffix) for suffix in [".jsonl", ".stderr", ".json"])
    if any(x.exists() for x in [raw, err, meta]):
        raise FileExistsError(name)
    with device.package(args.package, out, args.name) as stage:
        if args.fp16_audit or args.mnn_fp16_audit:
            prefix = out / f"{args.name}-fp16-probe"
            argv = shlex.join(["taskset", "80", f"{stage}/recognize", f"{stage}/model", "smoke.list", "1", "1", "0"])
            env = "ZIPFORMER_FP16_AUDIT" if args.fp16_audit else "MNN_ENCODER_FP16_AUDIT"
            probe = f"cd {REMOTE} && LD_LIBRARY_PATH={stage}/lib {env}=1 {argv}"
            (prefix.with_suffix(".cmd")).write_text(probe + "\n", encoding="utf-8")
            with prefix.with_suffix(".jsonl").open("xb") as stdout, prefix.with_suffix(".log").open("xb") as stderr:
                rc = device.adb("shell", probe, stdout=stdout, stderr=stderr)
            log = prefix.with_suffix(".log").read_text(encoding="utf-8")
            if args.fp16_audit:
                rc.check_returncode()
                seen = {int(layer) for layer in re.findall(r"mix_half_conv_(\d+)=16-bit[^\n]*32-bit[^\n]*ASIMDHP", log)}
                if seen != set(args.audit_layers):
                    raise ValueError(f"Unexpected real FP16/FP32 boundaries: {log}")
            else:
                verified = rc.returncode == 0 and bool(re.search(r"arm82_ffn_convolutions=[1-9]\d*\b", log))
                prefix.with_suffix(".json").write_text(
                    json.dumps({"exit_code": rc.returncode, "arm82_ffn_half_buffers_verified": verified}) + "\n",
                    encoding="utf-8",
                )
        cmd = trial_command(stage, "mixed-precision/trial.list", 2, args.encoder_memory)
        before = device.temp()
        print(f"{name.name}: {before} C", flush=True)
        with raw.open("xb") as stdout, err.open("xb") as stderr:
            result = device.adb("shell", cmd, stdout=stdout, stderr=stderr)
        meta.write_text(json.dumps({"case": args.name, "block": args.block, "cmd": cmd,
                                    "battery_before_c": before, "battery_after_c": device.temp(),
                                    "exit_code": result.returncode}, indent=2) + "\n", encoding="utf-8")
        if result.returncode:
            print(err.read_text(encoding="utf-8", errors="replace"))
            result.check_returncode()
        rows = [json.loads(x) for x in raw.read_text(encoding="utf-8").splitlines()]
        if not rows or rows[0]["kind"] != "load" or rows[-1]["kind"] != "memory":
            raise ValueError(f"Incomplete output: {raw}")
        if sum(r["kind"] == "wav" for r in rows) != 36 + len(stress):
            raise ValueError(f"Incomplete WAV set: {raw}")
        if args.encoder_memory and f"encoder_memory={args.encoder_memory} precision=high" not in err.read_text(
                encoding="utf-8", errors="replace"):
            raise ValueError(f"Runner did not confirm encoder memory mode: {err}")
        if args.simpleperf:
            record_profile(device, stage, out, args.name, args.encoder_memory)


if __name__ == "__main__":
    main()
