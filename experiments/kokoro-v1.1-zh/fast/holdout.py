"""Check conversational Mandarin not used to select the voice. Run with fixtures/.frontend."""
import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

from speak import make_input
from stage import STATE, ZH, adb, profile, stage_path, titan
sys.path.insert(0, str(ZH))
from verify_np7 import compare, dump, sound
from check_asr import edit_distance, normalize
import numpy as np

TEST = {
    "tea": "茶还热，慢点喝。",
    "rain": "雨停了，我们沿着河边慢慢往回走。拐过街角，面包店的灯还亮着。你想不想进去坐一会儿？",
}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--voice", choices=["zm_010", "zf_001"], default="zm_010")
    args = p.parse_args()
    dest = stage_path(STATE.read_text().strip())
    titan()
    args.out.mkdir(parents=True)
    root = adb("shell", f"mktemp -d {dest}/test.XXXXXX")
    if not re.fullmatch(re.escape(dest) + r"/test\.[A-Za-z0-9]{6}", root):
        raise RuntimeError(root)
    adb("push", ZH.parent/"p0-ort-offline-20261206/kokora", root+"/")
    adb("push", ZH/"np7-official-gain/cpu-smart.onnx", root+"/smart.onnx")
    adb("shell", f"chmod 700 {root}/kokora")
    result = {}
    for case, text in TEST.items():
        folder = args.out/case
        folder.mkdir()
        make_input(text, args.voice, folder)
        adb("push", folder, root+"/"+case)
        cpu = adb("shell", f"cd {root} && LD_LIBRARY_PATH=.. taskset f0 ./kokora smart {case} "
                           f"{case}.f32 1 0 4")
        runs = adb("shell", f"cd {dest}/{profile(args.voice)} && LD_LIBRARY_PATH=.. taskset f0 ../stream pipe "
                            f"{root}/{case} {root}/{case}-fast 3")
        c = json.loads(cpu.splitlines()[-1])
        rows = list(map(json.loads, runs.splitlines()))
        def spans(parts):
            return [(s["begin"], s["end"], s["frames"]) for s in parts]
        if len(rows)!=3 or not all(spans(r["parts"]) == spans(c["segments"]) for r in rows):
            raise ValueError("Different segment coverage")
        for key in (case, case+"-fast"):
            adb("pull", f"{root}/{key}.f32", folder)
        x,y = (np.fromfile(folder/(s+".f32"), "<f4") for s in (case, case+"-fast"))
        q = compare(x, y, [n["frames"] for n in c["segments"]])
        wav = (args.out/f"{case}.wav").resolve()
        sound(wav,y)
        path = f"/mnt/{wav.drive[0].lower()}/{wav.as_posix()[3:]}"
        asr = subprocess.run(["wsl", "-d", "Ubuntu-22.04", "--exec", "bash",
                              "/mnt/d/sensevoice/run-sensevoice.sh", path],
                             check=True, capture_output=True, timeout=90)
        if not asr.stdout.strip() or b"compute failed" in asr.stderr:
            raise RuntimeError(f"ASR failed for {case}: {asr.stderr[-500:]}")
        decoded = asr.stdout.decode().strip()
        edits = edit_distance(normalize(text), normalize(decoded))
        result[case] = dict(text=text, voice=args.voice, asr=decoded, edits=edits,
                            cpu=c, fast=rows, quality=q)
        dump(args.out/"results.json", result)
        print(case, decoded, edits, q["parts"], flush=True)
    adb("shell", f"cd {root} && rm smart.onnx")
    if not all(r["quality"]["passes"] and not r["edits"] for r in result.values()):
        raise SystemExit("Holdout failed")


if __name__ == "__main__":
    main()
