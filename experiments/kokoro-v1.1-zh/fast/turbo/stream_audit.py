"""Reconstruct playback margins and opening trims from completed Android measurements. No device I/O."""
import argparse
from collections import Counter
import json
from pathlib import Path
from statistics import median


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def schedule(rows):
    """Time in ms. Both endpoints are on Android's process-relative clock."""
    origin=rows[0]["main_first_ms"]
    samples=0
    margins=[]
    for i,r in enumerate(rows):
        first,last=r["main_first_ms"],r["main_last_ms"]
        if (r["i"]!=i or first>last or (i and first<rows[i-1]["main_last_ms"])
                or r["samples"]<=0 or r["samples"]!=sum(p["frames"]*600 for p in r["parts"])):
            raise ValueError(f"Invalid native receipt for clause {i+1}")
        if i:
            # Conservative: require even the LAST byte of each subsequent
            # clause to arrive before playback needs the FIRST sample.
            margin=origin+samples/24-last
            margins.append(round(margin,3))
        samples+=r["samples"]
    if not margins:
        raise ValueError("No follow-on clauses")
    return dict(total_samples=samples,first_request_ms=rows[0]["first_ms"],
                first_clause_delivery_span_ms=round(rows[0]["main_last_ms"]-origin,3),
                total_ms_from_first_read=round(rows[-1]["main_last_ms"]-origin,3),
                worst_clause=2+margins.index(min(margins)),minimum_ms=min(margins),
                median_ms=median(margins),subsequent_full_clause_margins_ms=margins)


def audit(root):
    steady=root/"steady"
    book=read(steady/"result.json")
    budget=schedule(book["requests"])
    reference=root/"readings/zf_001-800-studio-turbo.pcm16"
    if (book["clauses"]!=len(book["requests"]) or book["matched_bytes"]!=reference.stat().st_size
            or book["matched_bytes"]!=2*budget["total_samples"]):
        raise ValueError("Incomplete playback-paced audio")
    temps=[json.loads(s) for s in (steady/"thermal.jsonl").read_text().splitlines()]
    running=[s for s in temps if s["phase"]=="running"]
    if len(running)!=book["observations"] or any(
            max(s[k] for s in running)!=v for k,v in book["maximum_observed"].items()):
        raise ValueError("Inconsistent thermal trace")
    delivery={}
    for name in ("d32","d200","zf_001-d200","zm_010-d200","zf_001-ok","zm_010-ok","zf_001-long"):
        a,b=(read(root/group/(name+".json")) for group in ("playback","playback-fast"))
        if (not a["complete_match"] or not b["unaltered_suffix"] or
                a["received_bytes"]-b["received_bytes"]!=b["skipped_samples"]*2):
            raise ValueError(f"PCM suffix disagreement: {name}")
        delivery[name]=dict(skipped_ms=b["skipped_samples"]/24,
                            first_ms=[a["first_ms"],b["first_ms"]],
                            active_ms=[a["predicted_active_ms"],b["predicted_active_ms"]],
                            initial_wait_ms=[a["minimum_initial_wait_ms"],b["minimum_initial_wait_ms"]])
    return dict(steady=budget,steady_hal=Counter(s["status"] for s in running),
                quick_start_order=["untrimmed","quick_start"],external_consumer=delivery)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    root=p.parse_args().root
    result=audit(root)
    (root/"stream-audit.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    print("Minimum full-clause lead:",result["steady"]["minimum_ms"],"ms; HAL:",result["steady_hal"])
