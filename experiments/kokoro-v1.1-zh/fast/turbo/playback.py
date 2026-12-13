"""Use an Android stdout consumer to test streaming continuity at the source rate."""
import argparse
import json
from pathlib import Path
import re

import numpy as np

from measure import Device, HERE, DOZEN, NARRATION, LENGTH, LEAD, dump, get_case, isolated, validate
from samples import source_case, policy, READINGS, NARRATED
from stage import stage_path, titan
from voices.check_audio import levels


def prefix_size(expected,row):
    pcm=np.frombuffer(expected,"<i2").astype(np.int32)
    first=row["parts"][0]["frames"]*600
    active=np.flatnonzero(np.abs(pcm[:first])>32)
    limit=min(650*24,first//3,int(active[0])-80*24) if len(active) else 0
    return next((k for k in range(limit//120*120,0,-120) if abs(pcm[k])<=2),0)


def check_prefix(expected,actual,row,quick):
    if not quick:
        if actual!=expected or row.get("skipped_samples"):
            raise ValueError("Live PCM differs from the original")
        return 0
    cut=prefix_size(expected,row)
    if row.get("skipped_samples")!=cut or actual!=expected[2*cut:]:
        raise ValueError("Expected the unchanged waveform after the verified quiet prefix")
    return cut


def analyze(arrivals,pcm,parts,skip=0):
    table=np.asarray(arrivals,dtype=np.int64)
    end,us=table.T
    prev=np.r_[0,end[:-1]]
    if (np.any(end<=prev) or end[-1]!=len(pcm) or np.any(np.diff(us)<0)
            or np.max(end-prev)>4096):
        raise ValueError("Invalid arrival trace")
    # Every read makes a new prefix available. Only complete int16 samples
    # count. The current read needs to be ready before the old prefix runs out.
    first=us[np.searchsorted(end,2)]/1000
    deadline=us/1000-(prev//2)/24
    start=max(first,float(np.max(deadline)))
    audio=np.frombuffer(pcm,"<i2").astype(np.float32)/32767
    onset=levels(audio)["leading_ms"]
    available=us[np.searchsorted(end,(onset+5)*48)]/1000
    offsets=np.cumsum([0]+[p["frames"]*600 for p in parts])
    offsets[1:]-=skip
    assert offsets[-1]==len(audio)
    begins=us[np.searchsorted(end,offsets[:-1]*2+2)]/1000
    margin=start+offsets[1:-1]/24-begins[1:]
    return dict(first_ms=first,first_active_window_received_ms=available,onset_ms=onset,
                last_ms=us[-1]/1000,chunks=len(end),received_bytes=len(pcm),
                first_uninterrupted_start_ms=start,minimum_initial_wait_ms=start-first,
                predicted_active_ms=start+onset,segment_start_arrivals_ms=begins.tolist(),
                smallest_following_segment_margin_ms=float(np.min(margin)) if len(margin) else None)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",type=stage_path)
    p.add_argument("root",type=Path,help="Parent of paired, long, readings")
    p.add_argument("--binary",type=Path,default=HERE/"build/consumer")
    p.add_argument("--exact",nargs="+",type=int,default=[])
    p.add_argument("--quick-start",action="store_true")
    p.add_argument("--cases",nargs="+",choices=("zf_001-d200","zf_001-long","zm_010-d200","zm_010-long",
                   "zf_001-ok","zm_010-ok","d32","d200","long",LENGTH,*READINGS),
                   default=["zf_001-d200",LENGTH,LEAD])
    a=p.parse_args()
    titan()
    out=a.root/("playback-fast" if a.quick_start else "playback")
    out.mkdir(exist_ok=True)
    d=Device(None,out)
    d.remote=a.stage
    temp=d.shell(f"mktemp -d {a.stage}/receive.XXXXXX")[0].strip()
    if not re.fullmatch(re.escape(a.stage)+r"/receive\.[a-zA-Z0-9]{6}",temp):
        raise ValueError(temp)
    d.call("push",a.binary,temp+"/consumer")
    d.shell(f"chmod 700 {temp}/consumer")
    for case in a.cases:
        path=out/f"{case}.json"
        if path.exists():
            raise FileExistsError(path)
        folder=("readings" if case in READINGS else "long" if case==LENGTH
                else "fresh" if case.endswith("-ok") else "paired")
        expected=(a.root/folder/f"{case}-turbo.pcm16").read_bytes()
        _,_,cuts=get_case(case)
        source=source_case(case)
        command=(f"cd {a.stage}/turbo && LD_LIBRARY_PATH=.. {policy(case)} "
                 f"KOKORO_QUICK_START={int(a.quick_start)} "
                 f"taskset f0 {temp}/consumer ../{source} {temp}/received.pcm16")
        log=isolated(d,command,case,("precision_bench","endurance","recognize","zipformer_bench"))
        rec,=(json.loads(line) for line in log.splitlines() if line.startswith('{"bytes_us":'))
        raw=(out/f"{case}.log").read_text().splitlines()
        row,=(json.loads(line) for line in raw if line.startswith('{"i":'))
        validate(row,cuts,NARRATION if case in NARRATED else DOZEN,a.exact)
        d.call("pull",temp+"/received.pcm16",out/"received.pcm16")
        actual=(out/"received.pcm16").read_bytes()
        skip=check_prefix(expected,actual,row,a.quick_start)
        stats=analyze(rec["bytes_us"],actual,row["parts"],skip)
        dump(path,{**stats,"native_first_ms":row["main_first_ms"],"skipped_samples":skip,
                   "complete_match":skip==0,"unaltered_suffix":True})
        (out/"received.pcm16").unlink()
        print(case,stats["first_ms"],stats["minimum_initial_wait_ms"],stats["predicted_active_ms"],flush=True)
    d.shell(f"cd {temp} && rm received.pcm16 consumer && rmdir {temp}")


if __name__=="__main__":
    main()
