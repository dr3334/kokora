"""Mandarin speaker banks shared by the one-shot CLI and release builder."""
import json
from pathlib import Path
import re

HERE=Path(__file__).resolve().parent
STANDARD=("zf_001","zf_048","zf_094","zm_010","zm_050","zm_100")


def accepted():
    review=HERE/"casting/review.json"
    if not review.exists():
        return set(STANDARD)
    rows=json.loads(review.read_text(encoding="utf-8"))["voices"]
    return {name for name,r in rows.items() if re.fullmatch(r"z[fm]_[0-9]{3}",name)
            and r["d200"]["valid"] and r["long"]["valid"]}


def bank(voice):
    if voice in STANDARD:
        path=HERE.parent/f"voices/{voice}/d200/voice.bin"
    elif voice in accepted():
        path=HERE/f"build/banks/{voice}.bin"
    else:
        raise ValueError(f"{voice} has no approved short and long recordings")
    if not path.is_file() or path.stat().st_size!=511*256*4:
        raise ValueError(f"Missing or incomplete Mandarin speaker bank: {path}")
    return path
