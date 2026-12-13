"""Offline, no third-party packages: replay the public data; never time a PC."""
import argparse
import json
from pathlib import Path
from statistics import median

from reproduce import CAPS, EXACT, REPO, U, Z, read

def predict(d):
    if not 1 <= d <= CAPS[-1]:
        raise ValueError("Expected a single segment of 1..240 frames")
    if d in EXACT:
        return f"full_{d}.dla"
    return f"generator_{next(c for c in CAPS if c>=d)}.dla"

def explain(d):
    print(f"d={d:3} → {predict(d):17} → {d*600:6} samples → {d*600/24000:.3f} s")

def replay():
    cases = read(REPO/Z/"titan-cases.json")
    print("标准样本：文字 / 音色 / 语速 → 实际帧数 → Turbo+ 计划")
    for key,case in cases.items():
        if "d" in case:
            print(case["text"],case["voice"],case["speed"],end="  ")
            explain(case["d"])
    print("\n历史 Titan 1：只算热请求 last_ms，单位 ms；不在本机测速")
    paired = REPO/U/"final/paired"
    gains=[]
    for case in read(paired/"results.json"):
        values=[]
        for arm in ("base","current","turbo"):
            hot=[]
            for i in range(6):
                log=paired/f"{case}-{arm}-{i}.log"
                rows=[json.loads(s) for s in log.read_text(encoding="utf-8").splitlines() if s.startswith("{")]
                if [r["i"] for r in rows] != [0,1,2]:
                    raise ValueError(log)
                hot.extend(r["last_ms"] for r in rows[1:])
            values.append(median(hot))
        four,five,turbo=values
        gains.append(four/turbo)
        print(f"{case:13} 四档 {four:8.2f}  五档 {five:8.2f}  Turbo+ {turbo:8.2f}  四档/Turbo+ {four/turbo:.3f}×")
    print(f"九项加速比的中位数：{median(gains):.3f}×")

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("frames",type=int,nargs="*")
    args=p.parse_args()
    if not args.frames:
        replay()
    for d in args.frames:
        explain(d)
