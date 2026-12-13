"""WSL/NP7 host: extract common constants into the last physical DLA input."""
from pathlib import Path
from tempfile import TemporaryDirectory
import argparse
import os
import subprocess
import shutil


def extract(src,out,caps,mode,dense=None,exact=()):
    host=Path(os.getenv("NEURON_SDK_HOST","/mnt/d/np7/neuropilot-sdk-basic-7.0.8-build20240807/neuron_sdk/host"))
    out.mkdir(exist_ok=False,parents=True)
    sources={f"generator_{c}.dla":src/f"generator_{c}.dla" for c in caps}
    sources.update({f"full_{c}.dla":dense/f"generator_{c}.dla" for c in exact})
    names=list(sources)
    # extract-shared performs fine-grained random writes. Keep its working
    # set inside WSL and copy each completed file to Windows exactly once.
    with TemporaryDirectory(prefix="zh11-") as local:
        tmp=Path(local)
        cmd=[str(host/"bin/extract-shared"),"-e",mode,"-s","weights.bin"]
        for f in names:
            shutil.copyfile(sources[f],tmp/("in_"+f))
            cmd.extend(["-i","in_"+f,"-o",f])
        env=dict(os.environ,LD_LIBRARY_PATH=str(host/"lib"))
        with (out/"extraction.log").open("wb") as log:
            subprocess.run(cmd,cwd=tmp,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
        for f in names+["weights.bin"]:
            shutil.copyfile(tmp/f,out/f)
    before=sum(path.stat().st_size for path in sources.values())
    after=sum((out/f).stat().st_size for f in names+["weights.bin"])
    print(f"{mode}: {before:,} -> {after:,} B, {(out/'weights.bin').stat().st_size:,} B shared")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("source",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--caps",type=int,nargs="+",default=[116,32,65,100,128,160,200])
    p.add_argument("--mode",choices=["diff","union"],default="diff")
    p.add_argument("--dense",type=Path,help="Unshared mask-free archives from dense.py")
    p.add_argument("--exact",type=int,nargs="+",default=[])
    a=p.parse_args()
    if not all(1<=d<=200 or d in (216,240) for d in a.caps) or len(set(a.caps))!=len(a.caps):
        p.error("Use distinct capacities in 1..200 or 216, 240")
    if bool(a.exact)!=bool(a.dense) or (a.exact and
        (a.exact!=sorted(set(a.exact)) or a.exact[0]<1 or a.exact[-1]>200)):
        p.error("Use --dense and --exact together, durations strictly increasing in 1..200")
    extract(a.source.resolve(),a.out.resolve(),a.caps,a.mode,a.dense,a.exact)
