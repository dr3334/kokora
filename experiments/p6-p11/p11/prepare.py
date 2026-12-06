"""Create P11-only source from the current unmodified smart planner."""
from pathlib import Path
H = Path(__file__).resolve().parent
R = H.parents[2]

def one(text, old, new):
    if text.count(old) != 1:
        raise ValueError("smart.h source interface changed: " + old)
    return text.replace(old, new, 1)

def main():
    s = (R / "segmentation/smart.h").read_text(encoding="utf-8")
    s = one(s, "#include <algorithm>", "#include <algorithm>\n#include <functional>\n#include \"firstcut.h\"")
    s = one(s, "    std::vector<Part> parts;", "    std::vector<Part> parts;\n    std::function<void(const Part&)> on_part;\n    bool short_first = false;")
    s = one(s, "            return;\n        }\n        ++probes;", "            if(on_part) on_part(parts.back());\n            return;\n        }\n        ++probes;")
    s = one(s, "            const size_t cut=choose(start,hi,marks,sum,sum.back()/groups,budget);", """            const size_t first_cut=short_first && parts.empty() && start==0
                ? p11::first_cut(start, hi, marks, sum, d[0]+d[len+1]) : 0;
            const size_t cut=first_cut ? first_cut : choose(start,hi,marks,sum,sum.back()/groups,budget);""")
    d = H / "build"
    d.mkdir(exist_ok=True)
    (d / "smart_stream.h").write_text(s, encoding="utf-8", newline="\n")

if __name__ == "__main__":
    main()
