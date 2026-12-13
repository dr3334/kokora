"""Collect the official Mandarin style tensors at the same ModelScope revision."""
import json
from pathlib import Path
import re
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from voices.make_cases import BASE, REV, dump, keep_bytes, voice_bank

BANKS=HERE/"build"/"banks"
CATALOG=HERE/"casting"/"catalog.json"


def collect():
    files=json.loads((BASE/"source/modelscope-files.json").read_text(encoding="utf-8-sig"))
    meta={v["Path"]:v for v in files["Data"]["Files"]}
    voices=sorted(Path(f).stem for f in meta if re.fullmatch(r"voices/z[fm]_\d{3}\.pt",f))
    if len(voices)!=100 or len(set(voices))!=100:
        raise ValueError("Unexpected Mandarin voice catalog")
    BANKS.mkdir(parents=True,exist_ok=True)
    CATALOG.parent.mkdir(parents=True,exist_ok=True)
    origins={}
    for i,voice in enumerate(voices,1):
        bank,info=voice_bank(voice,meta)
        if len(bank)!=511*256*4:
            raise ValueError(voice)
        keep_bytes(BANKS/f"{voice}.bin",bank)
        origins[voice]=info
        print(i,voice,flush=True)
    dump(CATALOG,dict(revision=REV,voices=origins))


if __name__=="__main__":
    collect()
