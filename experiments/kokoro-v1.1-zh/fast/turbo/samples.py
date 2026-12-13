"""Generate additional Mandarin inputs and fresh same-device CPU references."""
import argparse
import json
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from stage import ZH, FAST, stage_path, titan

WORK = HERE/"build"/"samples"
FIXED = "zf_001-800-luo"
LEAD = "zf_001-800-lead"
READ = "zf_001-800-narrate"
STUDIO = "zf_001-800-studio"
NARRATED = (READ,STUDIO)
READINGS = (FIXED,LEAD,*NARRATED)
TEXTS = json.loads((HERE/"samples.json").read_text(encoding="utf-8"))
EXTRA = {f"{v}-{k}": (v,text) for v in ("zm_010","zf_001") for k,text in TEXTS.items()}
EXTRA[FIXED] = ("zf_001",(FAST/"long800/text.txt").read_text(encoding="utf-8").strip())
EXTRA[STUDIO] = EXTRA[FIXED]


def readings_for(name):
    if name in READINGS:
        return HERE/("readings-studio.json" if name==STUDIO else "readings-800.json")
    return None


def source_case(name):
    return FIXED if name in (LEAD,READ) else name


def policy(name):
    return f"KOKORO_FIRST_CLAUSE={int(name==LEAD)} KOKORO_NARRATE={int(name in NARRATED)}"


def prepare(cases):
    from speak import make_input, mandarin
    plain = mandarin()
    for name in cases:
        if not re.fullmatch(r"[a-z0-9_-]+",name):
            raise ValueError(name)
        voice, text = EXTRA[name]
        folder = WORK/name
        folder.mkdir(parents=True,exist_ok=False)
        read = mandarin(readings_for(name)) if name in READINGS else plain
        make_input(text,voice,folder,phonemize=read)
        if name in READINGS:
            ids = np.fromfile(folder/"input_ids.bin","<i8")
            original=FAST/"build/long800"
            old = np.fromfile(original/"input_ids.bin","<i8")
            edits=[183,240,286,296,524,525,528,1582,2662] if name==STUDIO else [286]
            if (len(ids)!=2843 or np.flatnonzero(ids!=old).tolist()!=edits or
                    any((folder/f).read_bytes()!=(original/f).read_bytes() for f in ("voice.bin","cuts.bin","speed.bin"))):
                raise ValueError("Unexpected change to the original 800-character G2P")
        print(name, (folder/"cuts.bin").stat().st_size, "phones",flush=True)


def clauses(d,root,folder,path,count,name):
    """Bound CPU duty cycles; only for the independent punctuation oracle."""
    from measure import isolated
    ids=np.fromfile(folder/"input_ids.bin","<i8")
    marks=np.fromfile(folder/"cuts.bin","u1")
    stops=[0,*(np.flatnonzero(marks>=3)+1).tolist()]
    # render_text trims spaces at internal (not document) boundaries.
    # No kept batch may start on a space; include one following clause
    # so the preceding trailing space is treated as internal, then drop
    # the extra clause by its measured integer frame count.
    if stops[-1]!=len(ids) or len(ids)!=len(marks) or np.any(ids[stops[1:-1]]==16):
        raise ValueError("Cannot preserve the original clause boundaries")
    parts,waves=[],[]
    reused=[]
    if name==STUDIO:
        # Narration runs one independent graph per clause. Only reuse whole
        # groups from the same CPU oracle when every input byte agrees.
        prior=WORK/FIXED
        base=json.loads((HERE/f"reference/{READ}.json").read_text())
        baseline=np.fromfile(WORK/f"{READ}.f32","<f4")
        earlier=np.fromfile(prior/"input_ids.bin","<i8")
        if (any((prior/f).read_bytes()!=(folder/f).read_bytes() for f in ("cuts.bin","speed.bin","voice.bin"))
                or base["npu_runs"] or base["duration_only_runs"] or base["clauses_per_batch"]!=count
                or [p["end"] for p in base["segments"]]!=stops[1:] or len(ids)!=len(earlier)):
            raise ValueError("Incompatible narration oracle")
        samples=np.cumsum([0]+[p["frames"]*600 for p in base["segments"]])
        if samples[-1]!=len(baseline) or len(baseline)!=base["samples"]:
            raise ValueError("Truncated narration oracle")
    d.shell(f"cd {root} && mkdir chunk && ln ../{folder.name}/voice.bin ../{folder.name}/speed.bin chunk/")
    with TemporaryDirectory() as temp:
        tmp=Path(temp)
        for i in range(0,len(stops)-1,count):
            j=min(i+count,len(stops)-1)
            end=min(j+1,len(stops)-1)
            a,b=stops[i],stops[end]
            if name==STUDIO and np.array_equal(ids[a:b],earlier[a:b]):
                parts.extend(base["segments"][i:j])
                waves.append(baseline[samples[i]:samples[j]])
                reused.extend(range(i+1,j+1))
                continue
            ids[a:b].tofile(tmp/"input_ids.bin")
            marks[a:b].tofile(tmp/"cuts.bin")
            d.call("push",tmp/"input_ids.bin",tmp/"cuts.bin",root+"/chunk/")
            raw=isolated(d,f"cd {root} && LD_LIBRARY_PATH=.. {policy(name)} "
                         "taskset f0 ./kokora smart chunk take.f32 1 0 4",
                         f"{name}-cpu-{i}",("precision_bench","endurance","recognize","zipformer_bench"))
            row=json.loads(raw.strip().splitlines()[-1])
            d.call("pull",root+"/take.f32",tmp/"take.f32")
            wave=np.fromfile(tmp/"take.f32","<f4")
            cut=row["segments"]
            if (row["npu_runs"] or row["iteration"] or row["duration_only_runs"] or len(wave)!=row["samples"]
                    or sum(s["frames"]*600 for s in cut)!=len(wave) or not np.isfinite(wave).all()
                    or [s["begin"]+a for s in cut]!=stops[i:end]
                    or [s["end"]+a for s in cut]!=stops[i+1:end+1]):
                raise ValueError(row)
            keep=cut[:j-i]
            parts.extend(dict(s,begin=s["begin"]+a,end=s["end"]+a) for s in keep)
            waves.append(wave[:600*sum(s["frames"] for s in keep)])
            print("CPU reference:",j,"clauses",flush=True)
    d.shell(f"cd {root}/chunk && rm input_ids.bin cuts.bin voice.bin speed.bin && rmdir {root}/chunk")
    output=np.concatenate(waves)
    output.tofile(path)
    result=dict(samples=len(output),segments=parts,npu_runs=0,duration_only_runs=0,clauses_per_batch=count)
    if reused:
        result.update(source=READ,reused_clauses_1_based=reused)
    return result


def cpu(remote,cases,narration=None,group=0):
    sys.path.insert(0,str(ZH))
    from verify_np7 import Device
    from measure import isolated
    titan()
    d = Device(None,WORK)
    root = d.shell(f"mktemp -d {remote}/reference.XXXXXX")[0].strip()
    if not re.fullmatch(re.escape(remote)+r"/reference\.[A-Za-z0-9]{6}",root):
        raise RuntimeError(root)
    runner=(HERE/"build/narrate-cpu/kokora" if narration else
            HERE/"build/lead-cpu/kokora" if LEAD in cases else
            ZH.parent/"p0-ort-offline-20261206/kokora")
    d.call("push",runner,root+"/")
    d.call("push",narration or ZH/"np7-official-gain/cpu-smart.onnx",root+"/smart.onnx")
    d.shell(f"chmod 700 {root}/kokora")
    logs = HERE/"reference"
    logs.mkdir(exist_ok=True)
    for name in cases:
        if not re.fullmatch(r"[a-z0-9_-]+",name):
            raise ValueError(name)
        source = source_case(name)
        folder = WORK/source
        path = WORK/(name+".f32")
        if path.exists():
            raise FileExistsError(path)
        if name==source:
            d.shell(f"mkdir {remote}/{source}")
            d.call("push",*folder.glob("*.bin"),f"{remote}/{source}/")
        if group:
            row=clauses(d,root,folder,path,group,name)
        else:
            out=isolated(d,f"cd {root} && LD_LIBRARY_PATH=.. {policy(name)} "
                         f"taskset f0 ./kokora smart ../{source} take.f32 1 0 4",
                         name+"-cpu",("precision_bench","endurance","recognize","zipformer_bench"))
            row = json.loads(out.strip().splitlines()[-1])
            d.call("pull",root+"/take.f32",path)
        samples = np.fromfile(path,"<f4")
        frames = [p["frames"] for p in row["segments"]]
        if (not frames or row["npu_runs"] or row["samples"]!=len(samples) or
                len(samples)!=sum(frames)*600 or not np.isfinite(samples).all() or
                row["segments"][-1]["end"]!=(folder/"cuts.bin").stat().st_size):
            raise ValueError(row)
        if name==LEAD and row["segments"][0]["end"]!=30:
            raise ValueError("Expected the opening clause ending at the first comma")
        if name in NARRATED:
            marks=np.fromfile(folder/"cuts.bin","u1")
            if ([x["end"] for x in row["segments"]]!=(np.flatnonzero(marks>=3)+1).tolist()
                    or not 200<max(frames)<=240 or len(frames)!=64):
                raise ValueError("The six-second CPU oracle must cover all 64 natural clauses")
        (logs/(name+".json")).write_text(json.dumps(row,indent=2)+"\n")
        print(name,frames,float(np.abs(samples).max()),flush=True)
    d.shell(f"cd {root} && rm take.f32 smart.onnx kokora && rmdir {root}")


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",nargs="?",help="Titan stage; omit to only prepare phone inputs")
    p.add_argument("--reuse",action="store_true",help="Reuse already generated input files")
    p.add_argument("--cases",choices=[*EXTRA,LEAD,READ],nargs="+",default=[n for n in EXTRA if n!=STUDIO])
    p.add_argument("--narration-model",type=Path,help="Six-second CPU model for the narration case only")
    p.add_argument("--cpu-group",type=int,default=0,help="Cool between groups of natural clauses; reference only")
    a = p.parse_args()
    if a.cpu_group<0 or (a.cpu_group and not a.narration_model):
        p.error("--cpu-group is for the narration oracle only")
    if LEAD in a.cases and not a.reuse and FIXED not in a.cases:
        p.error("Use --reuse with the corrected 800-character input already on the stage")
    if READ in a.cases or (a.stage and STUDIO in a.cases) or a.narration_model:
        if not (len(a.cases)==1 and a.cases[0] in NARRATED and a.narration_model and
                a.narration_model.is_file() and a.reuse and a.stage):
            p.error("Use --narration-model FILE --reuse with one prepared six-second reading")
    if not a.reuse:
        prepare([n for n in a.cases if n!=LEAD])
    if a.stage:
        cpu(stage_path(a.stage),a.cases,a.narration_model,a.cpu_group)
