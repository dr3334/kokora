"""Quality-only speaker screening on Titan; one paired CPU job list per voice."""
import argparse
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory

import numpy as np

from measure import CASES, VOICES, DOZEN, NARRATION, Device, FAST, HERE, WORK, EXTRA, dump, isolated, run, spans, timing
from stage import stage_path, titan, ZH

FIXED=("d200","long")
HOLDOUT=("ok","home","night","tea","bridge","rain")
OTHER=("precision_bench","endurance","zipformer_bench","recognize")
FILES=("input_ids.bin","cuts.bin","speed.bin")
CPU=ZH.parent/"p0-ort-offline-20261206/kokora"


def template(kind):
    if kind in FIXED:
        return CASES[kind]["text"],ZH/CASES[kind]["smart"]
    if kind in ("tea","rain"):
        root=FAST/"titan/female"
        return json.loads((root/"results.json").read_text(encoding="utf-8"))[kind]["text"],root/kind
    key="zf_001-"+kind
    return EXTRA[key][1],WORK/key


def setup(d,dest,kinds,archives):
    d.remote=d.shell(f"mktemp -d {dest}/cast.XXXXXX")[0].strip()
    if not re.fullmatch(re.escape(dest)+r"/cast\.[a-zA-Z0-9]{6}",d.remote):
        raise ValueError(d.remote)
    p=d.remote
    # Keep no mutable link to existing files. Only immutable models are linked;
    # write every new input and output inside this single-use directory.
    d.shell(f"cd {p} && mkdir turbo && ln ../stream ../libonnxruntime.so . && "
            "ln "+" ".join("../turbo/"+name for name in archives)+
            " ../turbo/packed.data ../turbo/ready.onnx ../turbo/tail.onnx ../turbo/weights.bin turbo/")
    d.call("push",CPU,p+"/kokora")
    d.call("push",ZH/"np7-official-gain/cpu-smart.onnx",p+"/smart.onnx")
    d.shell(f"chmod 700 {p}/kokora")
    for k in kinds:
        text,source=template(k)
        if np.fromfile(source/"speed.bin","<f4").tolist()!=[1.]:
            raise ValueError(f"Expected normal speed: {text}")
        d.shell(f"mkdir {p}/{k}")
        d.call("push",*(source/f for f in FILES),f"{p}/{k}/")


def cleanup(d,kinds,archives):
    p=d.remote
    for k in kinds:
        d.shell(f"cd {p}/{k} && rm {' '.join(FILES)} && rmdir {p}/{k}")
    archives=" ".join("turbo/"+name for name in archives)
    d.shell(f"cd {p} && rm {archives} turbo/ready.onnx turbo/tail.onnx turbo/weights.bin turbo/packed.data "
            f"stream libonnxruntime.so smart.onnx kokora && rmdir turbo && rmdir {p}")


def speaker(d,v,kinds,tmp,caps,exact):
    p=d.remote
    names={v+"-"+k:k for k in kinds}
    jobs=tmp/"jobs.tsv"
    bank=HERE/f"build/banks/{v}.bin"
    if not re.fullmatch(r"z[fm]_\d{3}",v) or bank.stat().st_size!=511*256*4:
        raise ValueError(v)
    d.call("push",bank,p+"/")
    for name,k in names.items():
        files=" ".join(k+"/"+x for x in FILES)
        d.shell(f"cd {p} && mkdir {name} && ln {files} {name}/ && ln {v}.bin {name}/voice.bin")
    # The two long holdouts get their own thermal admission, not another
    # minute of uninterrupted CPU work after the short responses.
    groups=[kinds[:4],kinds[4:5],kinds[5:]] if kinds==HOLDOUT else [kinds]
    cpu=[]
    for i,group in enumerate(groups):
        jobs.write_bytes("".join(f"{v}-{k}\t{v}-{k}-cpu.f32\n" for k in group).encode())
        d.call("push",jobs,p+"/")
        key=v+"-cpu"+(f"-{i}" if len(groups)>1 else "")
        raw=isolated(d,f"cd {p} && LD_LIBRARY_PATH=. taskset f0 ./kokora smart @jobs.tsv /dev/null 1 0 4",key,OTHER)
        batch=[json.loads(s) for s in raw.splitlines() if s.startswith("{") and '"job"' in s]
        if [r["job"] for r in batch]!=list(range(len(group))):
            raise ValueError(raw[-1000:])
        cpu.extend(batch)
    result={}
    for (name,k),row in zip(names.items(),cpu,strict=True):
        text,source=template(k)
        path=d.out/(name+"-cpu.f32")
        d.call("pull",p+"/"+path.name,path)
        cut=spans(row["segments"])
        ref=np.fromfile(path,"<f4")
        if row["iteration"] or row["npu_runs"] or len(ref)!=row["samples"] or cut[-1][1]!=(source/"cuts.bin").stat().st_size:
            raise ValueError(row)
        requests,quality=run(d,name,"turbo",0,2,"stream",(v,ref,cut),caps,p+"/take",OTHER,exact)
        result[name]=dict(voice=v,text=text,cpu=row,plans=len(caps)+len(exact),
                          quality={"turbo":quality},summary={"turbo":timing(requests)})
    for name in names:
        files=" ".join(name+"/"+x for x in (*FILES,"voice.bin"))
        d.shell(f"cd {p} && rm {files} {name}-cpu.f32 && rmdir {name}")
    d.shell(f"cd {p} && rm {v}.bin jobs.tsv take.f32 take.pcm16")
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",type=stage_path)
    parser.add_argument("out",type=Path)
    parser.add_argument("--voices",nargs="+")
    parser.add_argument("--holdout",action="store_true")
    parser.add_argument("--plus",action="store_true",help="Use the Turbo+ stage and 24 matching archives")
    parser.add_argument("--resume",action="store_true")
    a=parser.parse_args()
    voices=json.loads((HERE/"casting/catalog.json").read_text())["voices"]
    existing={item["voice"] for item in VOICES.values()}
    if a.holdout and not a.voices:
        parser.error("Choose finalists for holdout")
    chosen=a.voices or sorted(set(voices)-existing)
    if not set(chosen).issubset(voices) or len(set(chosen))!=len(chosen):
        parser.error("Choose distinct official Mandarin bank names")
    kinds=HOLDOUT if a.holdout else FIXED
    caps,exact=(NARRATION,range(31,41)) if a.plus else (DOZEN,())
    archives=[f"generator_{n}.dla" for n in caps]+[f"full_{n}.dla" for n in exact]
    titan()
    a.out.mkdir(exist_ok=a.resume,parents=True)
    path=a.out/"results.json"
    results=json.loads(path.read_text(encoding="utf-8")) if a.resume and path.exists() else {}
    if any(r.get("plans",12)!=len(archives) for r in results.values()):
        parser.error("Cannot resume with different decoder plans")
    chosen=[v for v in chosen if not all(v+"-"+k in results for k in kinds)]
    if not chosen:
        return
    d=Device(None,a.out)
    setup(d,a.stage,kinds,archives)
    with TemporaryDirectory() as folder:
        for v in chosen:
            if (a.out/"PAUSE").exists():
                print("Paused before",v,"remove PAUSE and use --resume",flush=True)
                break
            results.update(speaker(d,v,kinds,Path(folder),caps,exact))
            temporary=path.with_suffix(".tmp")
            dump(temporary,results)
            temporary.replace(path)
    cleanup(d,kinds,archives)
    bad=[name for name,row in results.items() if not row["quality"]["turbo"]["passes"]]
    print("screened",len(results),"not accepted:",bad,flush=True)


if __name__=="__main__":
    main()
