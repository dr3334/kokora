"""Reuse the P11 PCM consumer and add only an on-part hook to the stock planner."""
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = HERE / "build"
OUT.mkdir(exist_ok=True)


def replace_one(text, old, new):
    if text.count(old) != 1:
        raise RuntimeError(f"Source interface changed: {old!r}")
    return text.replace(old, new, 1)


source = (ROOT / "segmentation/smart.h").read_text(encoding="utf-8")
source = replace_one(source, "#include <algorithm>", "#include <algorithm>\n#include <functional>")
source = replace_one(source, "    std::vector<Part> parts;",
                     "    std::vector<Part> parts;\n    std::function<void(const Part&)> on_part;")
source = replace_one(source, "            return;\n        }\n        ++probes;",
                     "            if(on_part) on_part(parts.back());\n            return;\n        }\n        ++probes;")
(OUT / "smart_stream.h").write_text(source, encoding="utf-8", newline="\n")

source = (ROOT / "experiments/p6-p11/p11/stream_main.cc").read_text(encoding="utf-8")
preamble, marker, _ = source.partition("struct Mark {")
if not marker or "struct Pipe {" not in preamble or "status_kb(" not in preamble:
    raise RuntimeError("P11 consumer interface changed")
(OUT / "pcm_pipe.h").write_text("#pragma once\n" + preamble, encoding="utf-8", newline="\n")
