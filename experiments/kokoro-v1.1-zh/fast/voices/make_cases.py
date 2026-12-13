"""Build paired v1.1-zh smart inputs, changing only the official voice bank."""
import json
from pathlib import Path
import subprocess
import sys
from urllib.parse import urlencode

import numpy as np

HERE = Path(__file__).resolve().parent
BASE = HERE.parents[1]
sys.path.insert(0, str(BASE / "fixtures"))
sys.path.insert(0, str(BASE / "source"))
from fetch import REPO, REV, digest
from prepare import dump, keep_bytes, pinned_voice_storage

VOICES = ("zf_001", "zf_048", "zf_094", "zm_010", "zm_050", "zm_100")


def voice_bank(voice, catalog):
    name = f"voices/{voice}.pt"
    meta = catalog[name]
    if meta["Revision"] != REV:
        raise ValueError(f"Wrong checkpoint revision: {name}")
    url = REPO + "?" + urlencode({"Revision": REV, "FilePath": name})
    path = BASE / "fixtures" / name
    if not path.exists():
        path = HERE / path.name
    if not path.exists():
        tmp = path.with_suffix(".pt.part")
        subprocess.run(["curl", "-fsSL", "--retry", "2", "--output", str(tmp), url], check=True)
        if tmp.stat().st_size != meta["Size"] or digest(tmp) != meta["Sha256"]:
            raise ValueError(f"ModelScope transfer integrity mismatch: {name}")
        tmp.replace(path)
    bank = pinned_voice_storage(path)
    # Smart indexes row L; the official voice file indexes row L - 1.
    compat = bank[0].tobytes() + bank.tobytes()
    original = path.with_suffix(".smart.bin")
    if original.exists() and compat != original.read_bytes():
        raise ValueError(f"Mismatch with the existing smart voice: {voice}")
    return compat, dict(url=url, bytes=meta["Size"], modelscope_sha256=meta["Sha256"])


def main():
    files = json.loads((BASE / "source/modelscope-files.json").read_text(encoding="utf-8-sig"))
    catalog = {f["Path"]: f for f in files["Data"]["Files"]}
    inputs = json.loads((BASE / "titan-cases.json").read_text(encoding="utf-8"))
    cases, sources = {}, {}
    for voice in VOICES:
        bank, sources[voice] = voice_bank(voice, catalog)
        for case in ("d200", "long"):
            source = inputs[case]
            smart = BASE / source["smart"]
            fixture = json.loads((smart.parent / "fixture.json").read_text(encoding="utf-8"))
            if source["text"] != fixture["text"] or source["speed"] != 1.0:
                raise ValueError(f"Unexpected text or speed: {case}")
            output = HERE / voice / case
            output.mkdir(parents=True, exist_ok=True)
            for file, expected in (
                ("input_ids.bin", np.asarray(fixture["content_token_ids"], dtype="<i8")),
                ("cuts.bin", np.asarray(fixture["cuts"], dtype="u1")),
                ("speed.bin", np.asarray([source["speed"]], dtype="<f4")),
            ):
                data = expected.tobytes()
                if (smart / file).exists() and (smart / file).read_bytes() != data:
                    raise ValueError(f"Unexpected input: {case}/{file}")
                keep_bytes(output / file, data)
            keep_bytes(output / "voice.bin", bank)
            cases[f"{voice}-{case}"] = dict(text=source["text"], voice=voice, speed=1.0,
                                           smart=output.relative_to(BASE).as_posix())
    dump(HERE / "sources.json", dict(revision=REV, voices=sources))
    dump(HERE / "cases.json", cases)
    print(f"{len(cases)} smart inputs: {', '.join(sources)}")


if __name__ == "__main__":
    main()
