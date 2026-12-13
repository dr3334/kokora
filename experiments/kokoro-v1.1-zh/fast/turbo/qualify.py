"""Join the release checks without mixing screening, timing and stress results."""
from collections import Counter
import json
from pathlib import Path
from statistics import median
import wave

from check_installed import ARCHIVES
from cooling import ready
from measure import CASES, HERE, dump
from report import build, minimum
from selection import accepted

ROOT=HERE/"final"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def admissions(folder,n):
    rows=[json.loads(x) for x in (folder/"thermal.jsonl").read_text(encoding="utf-8").splitlines()]
    # A rejected "before" is followed by one or more "cooling" samples.
    # Only the final sample in that sequence admits the next request.
    gates=[r for r,next_row in zip(rows,rows[1:]) if r["phase"] in ("before","cooling")
           and next_row["phase"]!="cooling"]
    if (len(gates)!=n or rows[-1]["phase"]!="after"
            or any(not ready(r,cooling=r["phase"]=="cooling") for r in gates)):
        raise ValueError(f"Incomplete or invalid thermal admission in {folder}")
    return dict(gates=n,max_start_cpu_c=max(r["cpu_c"] for r in gates),
                max_start_skin_c=max(r["skin_c"] for r in gates),
                all_samples_by_status=Counter(r["status"] for r in rows))


def paired():
    build(ROOT,paired_only=True)
    current=read(ROOT/"paired/results.json")
    audit=read(ROOT/"audit.json")["paired"]
    for name,row in current.items():
        for arm,q in row["quality"].items():
            if not q["passes"] or q["npu_pcm_full_scale_samples"] or minimum(q)<35:
                raise ValueError(f"Failed quality: {name}/{arm}")
            for suffix in ("f32","pcm16"):
                path=Path("paired")/f"{name}-{arm}.{suffix}"
                if (ROOT/path).read_bytes()!=(HERE/"plus"/path).read_bytes():
                    raise ValueError(f"Cross-batch difference: {path}")
    ratios={}
    for control in ("base","current"):
        ratios[control]={}
        for metric in ("session_ms","main_first_ms","first_ms","last_ms"):
            values=[r["summary"][control][metric]["p50"]/r["summary"]["turbo"][metric]["p50"]
                    for r in current.values()]
            hits=sum(v["pairs"][control]["above_2x"][metric] for v in audit.values())
            ratios[control][metric]=dict(median=median(values),lo=min(values),hi=max(values),
                                         cases_ge_2x=sum(x>=2 for x in values),blocks_ge_2x=hits)
    return dict(inputs=len(current),arms=3,blocks_per_input=6,requests_per_block=3,
                matches_first_batch_f32_pcm16=True,p50=ratios,thermal=admissions(ROOT/"paired",486))


def voices():
    folder=ROOT/"banks"
    data=read(folder/"voices.json")
    rows=[json.loads(s) for s in (folder/"voices.requests.jsonl").read_text(encoding="utf-8").splitlines()]
    names=accepted()
    if (not data["pcm16_equal"] or data["installed"]!=100 or len(names)!=100 or
            set(data["voices"])!=names or len(rows)!=200):
        raise ValueError("Incomplete catalog")
    clips=read(HERE/"casting/review.json")["voices"]
    counts=Counter()
    for pos,item in enumerate(rows):
        v,kind=item["case"].split("-")
        row=item["request"]
        record=data["voices"][v][kind]
        parts=row["parts"]
        clip=clips[v][kind]
        if (not item["pcm16_equal"] or pos!=row["i"] or pos!=record["i"] or not clip["valid"]
                or data["text"][kind]!=CASES[kind]["text"]
                or [p["archive"] for p in parts]!=record["archives"]
                or 2*row["samples"]!=record["bytes"] or min(p["frames"] for p in parts)<=40):
            raise ValueError(f"Speaker check {pos}: {item['case']}")
        path=HERE/clip["wav"]
        with wave.open(str(path),"rb") as w:
            if (w.getparams()[:3]!=(1,2,24000) or w.getnframes()!=row["samples"]
                    or w.readframes(w.getnframes())!=path.with_suffix(".pcm16").read_bytes()):
                raise ValueError(f"Listening WAV differs from tested PCM: {path}")
        counts[kind]+=1
        counts["parts"]+=len(parts)
        counts["samples"]+=row["samples"]
    if counts["d200"]!=100 or counts["long"]!=100:
        raise ValueError("Missing short or long recordings")
    # One admission before opening the persistent session, then one per utterance.
    return dict(banks=len(names),pcm16_equal=True,thermal=admissions(folder,len(rows)+1),**counts)


def installed():
    r=read(ROOT/"installed/results.json")
    prior=set(r["prior_archives"])
    extra={entry["archive"] for entry in r["new_checks"].values()}
    if (not r["complete"] or extra!=set(r["new_archives"]) or prior & extra
            or prior | extra!=ARCHIVES):
        raise ValueError("Missing archive or reused result")
    checks=list(r["new_checks"].values())
    if not all(x["requests"]==2 and x["repeat_fp32_pcm16"] and x["quality"]["passes"]
               and not x["quality"]["npu_pcm_full_scale_samples"] for x in checks):
        raise ValueError("Failed repeat or waveform")
    return dict(previous=len(prior),new=len(extra),total=len(ARCHIVES),
                new_min_snr_db=min(minimum(x["quality"]) for x in checks))


def qualify():
    result=dict(paired=paired(),voices=voices(),archives=installed())
    dump(ROOT/"checks.json",result)
    return result


if __name__=="__main__":
    print(qualify())
