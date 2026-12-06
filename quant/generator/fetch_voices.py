"""Recreate the extra ModelScope voices pinned to the model revision."""
from pathlib import Path
from urllib.parse import urlencode
import subprocess
D=Path(__file__).resolve().parent/"voices";D.mkdir(exist_ok=True)
r="342bdb72ac003fa6ea7de2526a2bcece78cd6575";base="https://modelscope.cn/api/v1/models/onnx-community/Kokoro-82M-v1.0-ONNX/repo?"
for name in ("af_bella","am_michael","am_adam","af_nicole","am_fenrir"):
    f=D/(name+".bin")
    if f.is_file() and f.stat().st_size==522240:continue
    url=base+urlencode({"Revision":r,"FilePath":"voices/"+f.name})
    tmp=f.with_suffix(".part")
    subprocess.run(["curl","--fail","--location","--retry","2","--output",str(tmp),url],check=True)
    if tmp.stat().st_size!=522240:raise RuntimeError(f"Truncated voice file: {name}")
    tmp.replace(f)

