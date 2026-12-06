"""Read the two arm64 libraries from the existing Android Demo package."""
import argparse
from pathlib import PurePosixPath
import re
import subprocess

from measure import APK_PACKAGE, HERE


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--serial", required=True)
    args = p.parse_args()
    adb = ["adb", "-s", args.serial]
    paths = subprocess.check_output([*adb, "shell", "pm", "path", APK_PACKAGE], text=True).splitlines()
    path = next((x.removeprefix("package:") for x in paths if x.endswith("/base.apk")), "")
    if not re.fullmatch(r"/data/app/[-A-Za-z0-9_.~=/]+/base\.apk", path) or ".." in PurePosixPath(path).parts:
        raise ValueError(f"Unexpected Demo APK path: {path}")
    out = HERE / "input"
    out.mkdir(exist_ok=True)
    for name in ("libsherpa-mnn-jni.so", "libMNN.so"):
        data = subprocess.check_output([*adb, "exec-out", "unzip", "-p", path, f"lib/arm64-v8a/{name}"])
        if data[:4] != b"\x7fELF":
            raise ValueError(f"{name} is not an ELF library")
        (out / name).write_bytes(data)
    (out / "apk-path.txt").write_text(path + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
