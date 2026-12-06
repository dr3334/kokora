"""Download the pinned, size-checked ONNX, voice and tokenizer from ModelScope."""
import json
import subprocess
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "models/kokoro-v1.0"
REPO = "https://modelscope.cn/api/v1/models/onnx-community/Kokoro-82M-v1.0-ONNX/repo"
REV = "342bdb72ac003fa6ea7de2526a2bcece78cd6575"
META_REV = "6874c86e40d508f7527fa512b263b054a6b81aa8"
FILES = ["onnx/model.onnx", "voices/af_heart.bin", "tokenizer.json",
         "tokenizer_config.json", "config.json", "README.md"]


def fetch():
    with urlopen(REPO + "/files?" + urlencode({"Recursive": "true", "Revision": META_REV}), timeout=45) as response:
        catalog = {f["Path"]: f for f in json.load(response)["Data"]["Files"]}
    manifest = []
    for name in FILES:
        f = catalog[name]
        revision = META_REV if name == "README.md" else REV
        if f["Revision"] != revision:
            raise RuntimeError(f"Unexpected revision: {name}: {f['Revision']}")
        url = REPO + "?" + urlencode({"Revision": revision, "FilePath": name})
        path = MODEL / name
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.is_file() or path.stat().st_size != f["Size"]:
            tmp = path.with_suffix(path.suffix + ".part")
            subprocess.run(["curl", "--fail", "--retry", "2", "--location", "--output", str(tmp), url], check=True)
            if tmp.stat().st_size != f["Size"]:
                raise RuntimeError(f"Incomplete transfer: {name}")
            tmp.replace(path)
        manifest.append({"file": name, "bytes": f["Size"], "revision": revision, "url": url})
    (MODEL / "sources.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    fetch()
