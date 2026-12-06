"""Decode the two longer CPU/NP7 Mandarin pairs with local SenseVoice."""
import argparse
import json
from pathlib import Path
import subprocess
import unicodedata

from build_np7 import HERE, ROOT, dump


def normalize(text):
    return "".join(c for c in text if not c.isspace() and not unicodedata.category(c).startswith("P"))


def edit_distance(ref, got):
    row = list(range(len(got) + 1))
    for i, x in enumerate(ref, 1):
        next_row = [i]
        for j, y in enumerate(got, 1):
            next_row.append(min(row[j] + 1, next_row[j-1] + 1, row[j-1] + (x != y)))
        row = next_row
    return row[-1]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    a = p.parse_args()
    run = a.run.resolve()
    if not run.is_relative_to(HERE):
        p.error("Expected an isolated v1.1 run")
    cases = json.loads((run / "cases.json").read_text(encoding="utf-8"))
    result = {}
    for case in ("d200", "long"):
        target = cases[case]["text"]
        result[case] = {"reference": target}
        for mode in ("cpu", "npu"):
            stem = f"{case}-{mode}"
            wav = run / f"{stem}.wav"
            argv = ["wsl", "-d", "Ubuntu-22.04", "--", "bash", "/mnt/d/sensevoice/run-sensevoice.sh",
                    "/mnt/d/kokora/" + wav.relative_to(ROOT).as_posix()]
            p0 = subprocess.run(argv, capture_output=True, timeout=90)
            (run / f"{stem}.asr.log").write_bytes(p0.stderr)
            (run / f"{stem}.asr.txt").write_bytes(p0.stdout)
            p0.check_returncode()
            text = p0.stdout.decode("utf-8").strip()
            n = edit_distance(normalize(target), normalize(text))
            result[case][mode] = {"command": argv, "decoded": text, "character_edits": n,
                                  "cer": n / len(normalize(target))}
    dump(run / "asr.json", result)


if __name__ == "__main__":
    main()
