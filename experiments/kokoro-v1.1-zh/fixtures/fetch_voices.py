"""Fetch the two official voice packs from the pinned ModelScope checkpoint commit."""
import hashlib
import json
from pathlib import Path
import subprocess
from urllib.parse import urlencode

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / "source"
URL = "https://modelscope.cn/api/v1/models/hexgrad/Kokoro-82M-v1.1-zh/repo"
NAMES = ("zf_094", "zm_010")


def main():
    data = json.loads((SOURCE / "modelscope-files.json").read_text(encoding="utf-8-sig"))
    catalog = {f["Path"]: f for f in data["Data"]["Files"]}
    revision = catalog["config.json"]["Revision"]
    result = {}
    voice_dir = HERE / "voices"
    voice_dir.mkdir(exist_ok=True)
    for label in NAMES:
        name = f"voices/{label}.pt"
        meta = catalog[name]
        if meta["Revision"] != revision:
            raise ValueError(f"{name} does not match config revision")
        url = URL + "?" + urlencode({"Revision": revision, "FilePath": name})
        path = voice_dir / f"{label}.pt"
        if not path.exists():
            tmp = path.with_suffix(".pt.part")
            subprocess.run(["curl", "--fail", "--retry", "2", "--location", "--silent", "--show-error",
                            "--output", str(tmp), url], check=True)
            if tmp.stat().st_size != meta["Size"] or hashlib.sha256(tmp.read_bytes()).hexdigest() != meta["Sha256"]:
                raise ValueError(f"ModelScope voice integrity mismatch: {name}")
            tmp.replace(path)
        manifest_entry = {"file": f"voices/{path.name}", "revision": revision, "url": url,
                          "bytes": meta["Size"], "modelscope_sha256": meta["Sha256"]}
        if path.stat().st_size != manifest_entry["bytes"]:
            raise ValueError(f"Unexpected stored {label} size")
        result[label] = manifest_entry
    (voice_dir / "sources.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n",
                                         encoding="utf-8")
    print(f"ModelScope voices: {', '.join(result)} at {revision}")


if __name__ == "__main__":
    main()
