"""Exercise missing Turbo+ archives on the installed Titan stage, without redeploying or timing it."""
import argparse
import json
from pathlib import Path
import re

import numpy as np

from measure import (FAST, HERE, NARRATION, Device, admit_job, compare, dump, isolated,
                     pcm16, spans, validate)
from screen import OTHER
from stage import stage_path, titan


GRID=HERE/"pilot/frames"
EXACT=range(31,41)
ARCHIVES={f"generator_{d}.dla" for d in NARRATION} | {f"full_{d}.dla" for d in EXACT}
EXCLUDE=(*OTHER,"llama_bench","llama_cli","kokora")


def plan():
    audit=json.loads((HERE/"plus/audit.json").read_text(encoding="utf-8"))
    prior={a for group in audit.values() for case in group.values()
           for a,n in case["archives"].items() if n>0}
    if not prior<=ARCHIVES:
        raise ValueError(f"Unexpected prior archives: {prior-ARCHIVES}")
    grid=json.loads((GRID/"results.json").read_text(encoding="utf-8"))
    cpu=[json.loads(s) for s in (GRID/"cpu.log").read_text().splitlines() if '"job"' in s]
    missing=ARCHIVES-prior
    jobs={}
    for name,item in grid.items():
        d=item["frames"]
        cap=next(c for c in NARRATION if c>=d)
        archive=f"full_{d}.dla" if d in EXACT else f"generator_{cap}.dla"
        if archive not in missing:
            continue
        row=item["cpu"]
        ids,cuts=item["ids"],item["cuts"]
        if (name!=f"f{d:03d}" or row!=cpu[row["job"]] or row["iteration"] or row["npu_runs"]
                or spans(row["segments"])!=[[0,len(ids),d]] or row["samples"]!=600*d
                or not ids or len(ids)!=len(cuts) or not all(0<x<178 for x in ids)
                or not all(0<=x<=4 for x in cuts) or not 0<item["speed"]<float("inf")
                or not re.fullmatch(r"z[fm]_[0-9]{3}",item["voice"])):
            raise ValueError(f"Invalid Titan CPU fixture: {name}")
        ref=np.frombuffer((GRID/f"{name}-cpu.f32").read_bytes(),"<f4")
        bank=FAST/"voices"/item["voice"]/"d200/voice.bin"
        if (ref.size!=600*d or not np.isfinite(ref).all() or not np.any(ref)
                or bank.stat().st_size!=511*256*4):
            raise ValueError(f"Invalid reference or voice bank: {name}")
        # Previous candidate outputs and metrics are deliberately not inputs.
        prompt={key:item[key] for key in ("text","voice","speed","ids","cuts","frames")}
        jobs[name]=(archive,prompt,bank,ref)
        missing.remove(archive)
    if missing:
        raise ValueError(f"No matching CPU fixtures for {sorted(missing)}")
    return prior,jobs


def verify(log,job,wave,pcm):
    archive,prompt,_,ref=job
    rows=[json.loads(s) for s in log.splitlines() if s.startswith("{")]
    if [r["i"] for r in rows]!=[0,1]:
        raise ValueError("Expected two completed requests")
    d=prompt["frames"]
    for row in rows:
        validate(row,[[0,len(prompt["ids"]),d]],NARRATION,EXACT)
        part=row["parts"][0]
        loaded_once=part["load_ms"]>0 if row["i"]==0 else part["load_ms"]==0
        if part["archive"]!=archive or not loaded_once:
            raise ValueError(f"Wrong archive or repeated load: {part}")
    y=np.frombuffer(wave,"<f4")
    quality=compare(ref,y,[d])
    if not quality["passes"] or pcm!=pcm16(y).tobytes():
        raise ValueError(f"Waveform or PCM mismatch: {archive}: {quality}")
    return quality


def check(stage,out,prior,jobs):
    titan()
    out.mkdir(parents=True,exist_ok=False)
    device=Device(None,out)
    admit_job(device,"installed",EXCLUDE)
    inventory=device.shell(f"cd {stage}/turbo && ls -1 *.dla",name="inventory")[0]
    if set(inventory.splitlines())!=ARCHIVES:
        raise ValueError("Installed archive set differs from Turbo+")
    scratch=device.shell(f"mktemp -d {stage}/verify.XXXXXX")[0].strip()
    if not re.fullmatch(re.escape(stage)+r"/verify\.[A-Za-z0-9]{6}",scratch):
        raise ValueError(scratch)
    device.remote=scratch
    results={}
    report=dict(stage=stage,scratch=scratch,prior_source="plus/audit.json",prior_archives=sorted(prior),
                cpu_source="pilot/frames",new_checks=results,complete=False)
    for name,job in jobs.items():
        archive,prompt,bank,_=job
        # Reuse the original grid voice.bin instead of duplicating it on the host.
        local=out/name
        local.mkdir()
        np.asarray(prompt["ids"],"<i8").tofile(local/"input_ids.bin")
        np.asarray(prompt["cuts"],"u1").tofile(local/"cuts.bin")
        np.asarray([prompt["speed"]],"<f4").tofile(local/"speed.bin")
        target=f"{scratch}/{name}"
        device.shell(f"mkdir {target}")
        device.call("push",*sorted(local.iterdir()),bank,target+"/")
        # stream.cc rejects a byte difference in either FP32 or PCM16 before
        # emitting the second report. A nonzero exit also fails isolated().
        command=f"cd {stage}/turbo && LD_LIBRARY_PATH=.. taskset f0 ../stream pipe {target} {target} 2"
        log=isolated(device,command,name,EXCLUDE)
        quality=verify(log,job,device.audio(name),device.audio(name,"pcm16"))
        results[name]=dict(archive=archive,prompt=prompt,requests=2,repeat_fp32_pcm16=True,quality=quality)
        dump(out/"results.json",report)
        print(name,archive,quality["snr_db"],"dB; 2 requests passed",flush=True)
    new={r["archive"] for r in results.values()}
    if new!=ARCHIVES-prior:
        raise ValueError("Incomplete archive checks")
    report.update(complete=True,new_archives=sorted(new))
    dump(out/"results.json",report)
    print(f"{len(prior)} prior + {len(new)} newly verified = {len(ARCHIVES)} archives")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage",type=stage_path,help="Installed Turbo+ stage. Omit both options for a host-only plan.")
    parser.add_argument("--out",type=Path,help="Fresh directory for new evidence")
    args=parser.parse_args()
    if bool(args.stage)!=bool(args.out):
        parser.error("Supply both --stage and --out, or neither")
    prior,jobs=plan()
    print(f"{len(prior)} prior archives; {len(jobs)} planned checks:")
    for name,(archive,prompt,_,_) in jobs.items():
        print(name,prompt["voice"],prompt["text"],prompt["speed"],archive)
    if args.stage and jobs:
        check(args.stage,args.out,prior,jobs)
