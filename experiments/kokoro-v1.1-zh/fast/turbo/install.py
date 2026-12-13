"""Stage an independent, smoke-tested Turbo model on the connected Titan 1."""
import argparse
import json
from pathlib import Path
import re
import shutil
from tempfile import TemporaryDirectory

import numpy as np

from measure import FAST, HERE, CASES, VOICES, MORE, EXTRA, LENGTH, DOZEN, NARRATION, WORK, get_case, pcm16, compare, validate
from stage import ROOT, ZH, adb, stage_path, titan
from selection import accepted, bank, STANDARD
from samples import STUDIO

BUILD = HERE/"build"
STATE = BUILD/"stage.txt"
RUNTIME = ["stream","libonnxruntime.so"]
BINS = ("input_ids.bin","cuts.bin","speed.bin","voice.bin")
PREFIX = ("ready.onnx","packed.data")


def models(caps,exact):
    if tuple(caps) not in (DOZEN,NARRATION) or exact!=sorted(set(exact)) or any(
            type(d) is not int or d<31 or d>200 for d in exact):
        raise ValueError("Unexpected Turbo capacity set")
    names=[*PREFIX,"tail.onnx","weights.bin",*(f"generator_{c}.dla" for c in caps),
           *(f"full_{c}.dla" for c in exact)]
    if tuple(caps)==NARRATION:
        names.append("narrate.onnx")
    return names


def package(dest, prefix, tail, binary,all_voices=False):
    from check_selector import check
    selector=check(tail)
    caps=selector.get("caps",DOZEN)
    exact=selector.get("exact",[])
    model=models(caps,exact)
    files = {"stream": binary, "libonnxruntime.so": ROOT/"hybrid/build/jni/arm64-v8a/libonnxruntime.so"}
    if all_voices and not (HERE/"casting/review.json").is_file():
        raise ValueError("Run review_voices.py before building a full speaker package")
    names=sorted(accepted()) if all_voices else STANDARD
    if not set(STANDARD).issubset(names):
        raise ValueError("Missing standard speaker banks")
    files.update({f"voices/{v}.bin":bank(v) for v in names})
    files.update({"turbo/"+name:(prefix if name in (*PREFIX,"narrate.onnx") else tail)/name for name in model})
    sizes = {k:v.stat().st_size for k,v in files.items()}
    if not all(sizes.values()):
        raise ValueError("Empty package input")
    dest.mkdir(exist_ok=False,parents=True)
    (dest/"turbo").mkdir()
    (dest/"voices").mkdir()
    for key, src in files.items():
        shutil.copyfile(src,dest/key)
    manifest = dict(device="Titan 1",board="mt6897",runtime=7,caps=caps,exact=exact,bytes=sizes)
    (dest/"manifest.json").write_text(json.dumps(manifest,indent=2)+"\n")
    print(f"Packaged {sum(sizes.values()):,} bytes: {dest}")


def fixtures():
    for name,record in {**CASES,**VOICES}.items():
        yield name,ZH/record["smart"]
    for name,(voice,kind) in MORE.items():
        root=FAST/"titan"/("female" if voice=="zf_001" else "holdout")
        yield name,root/kind
    yield LENGTH,FAST/"build/long800"
    for name in EXTRA:
        if name!=STUDIO or (WORK/name).is_dir():
            yield name,WORK/name


def push_input(dest,name,folder):
    if not re.fullmatch("[a-z0-9_-]+",name):
        raise ValueError(name)
    adb("shell",f"mkdir {dest}/{name}")
    adb("push",*(folder/f for f in BINS),f"{dest}/{name}/")


def controls(dest,old):
    # Link only immutable model files; measurement output always goes to a fresh
    # scratch directory, never into either set of models.
    for arm in ("fast","guarded","base"):
        names = ["optimized.ort"] if arm=="base" else [*PREFIX,"tail.onnx"]
        names += [f"generator_{d}.dla" for d in (32,65,128,160,200) if d!=160 or arm!="base"]
        adb("shell",f"mkdir {dest}/{arm} && cd {old}/{arm} && ln {' '.join(names)} {dest}/{arm}/")
    for name,folder in fixtures():
        if name!="d65":
            push_input(dest,name,folder)


def smoke(dest,caps,exact):
    result = adb("shell", f"cd {dest}/turbo && LD_LIBRARY_PATH=.. taskset f0 ../stream pipe ../d65 ../test 2")
    rows=[json.loads(x) for x in result.splitlines()]
    if [r["i"] for r in rows]!=[0,1]:
        raise ValueError(result)
    _,ref,cuts=get_case("d65")
    for r in rows:
        validate(r,cuts,caps,exact)
    with TemporaryDirectory() as td:
        path = Path(td)
        for suffix in (".f32",".pcm16"):
            adb("pull",dest+"/test"+suffix,path)
        y = np.fromfile(path/"test.f32","<f4")
        quality = compare(ref,y,[d for _,_,d in cuts])
        if not quality["passes"] or pcm16(y).tobytes()!=(path/"test.pcm16").read_bytes():
            raise ValueError(quality)
    adb("shell",f"cd {dest} && rm test.f32 test.pcm16")
    print(f"D65: 2 runs, {len(y)} samples, {quality['snr_db']:.2f} dB")


def inventory(src):
    manifest=json.loads((src/"manifest.json").read_text())
    if (manifest["device"],manifest["board"],manifest["runtime"])!=("Titan 1","mt6897",7):
        raise ValueError("Unexpected package target")
    caps,exact=manifest["caps"],manifest.get("exact",[])
    model=models(caps,exact)
    banks=[k for k in manifest["bytes"] if re.fullmatch(r"voices/z[fm]_[0-9]{3}\.bin",k)]
    if banks and (not all(f"voices/{v}.bin" in banks for v in STANDARD)
                  or any(manifest["bytes"][k]!=511*256*4 for k in banks)):
        raise ValueError("Incomplete voice banks")
    keys=[*RUNTIME,*("turbo/"+name for name in model),*banks]
    sizes={k:(src/k).stat().st_size for k in keys}
    if sizes!=manifest["bytes"] or not all(sizes.values()):
        raise ValueError("Incomplete model package")
    return caps,exact,model,banks,sizes


def install(src,bench_from,state=STATE):
    caps,exact,model,banks,sizes=inventory(src)
    titan()
    if bench_from:
        stage_path(bench_from)
    dest=stage_path(adb("shell","mktemp -d /data/local/tmp/zh11.fast.XXXXXX"))
    print(dest,flush=True)
    adb("shell",f"mkdir {dest}/turbo")
    adb("push",*(src/k for k in RUNTIME),dest+"/")
    adb("push",*(src/"turbo"/k for k in model),dest+"/turbo/")
    if banks:
        adb("shell",f"mkdir {dest}/voices")
        adb("push",*(src/k for k in banks),dest+"/voices/")
    check=adb("shell",f"cd {dest} && chmod 700 stream && stat -c '%s' {' '.join(sizes)}")
    if list(map(int,check.splitlines()))!=list(sizes.values()):
        raise ValueError("Incomplete transfer to Titan")
    push_input(dest,"d65",ZH/CASES["d65"]["smart"])
    smoke(dest,caps,exact)
    if bench_from:
        controls(dest,bench_from)
    BUILD.mkdir(exist_ok=True)
    tmp=state.with_suffix(".tmp")
    tmp.write_text(dest+"\n")
    tmp.replace(state)
    print("Verified:",dest)


def options(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--plus",action="store_true",help="Use the Turbo+ release, including narration and the screened banks")
    p.add_argument("--package",type=Path)
    p.add_argument("--assemble",action="store_true",help="Create the package from local build outputs")
    p.add_argument("--prefix",type=Path,default=BUILD/"slimlin")
    p.add_argument("--tail",type=Path)
    p.add_argument("--binary",type=Path)
    p.add_argument("--package-only",action="store_true")
    p.add_argument("--all-voices",action="store_true",help="Bundle all approved Mandarin speaker banks for talk.py")
    p.add_argument("--trial",action="store_true",help="Save only to build/trial.txt without switching the active stage")
    p.add_argument("--bench-from",help="Include controls from a previous fast/stage.py --bench directory")
    a=p.parse_args(argv)
    if (a.package_only or a.all_voices) and not a.assemble:
        p.error("--package-only and --all-voices require --assemble")
    a.package=a.package or BUILD/("release2" if a.plus else "release1")
    a.tail=a.tail or BUILD/("plus" if a.plus else "balanced")
    a.binary=a.binary or BUILD/("plus-bin/stream" if a.plus else "talk-bin/stream")
    a.all_voices=a.all_voices or (a.plus and a.assemble)
    return a


if __name__=="__main__":
    a=options()
    if a.assemble:
        package(a.package,a.prefix,a.tail,a.binary,a.all_voices)
    if a.plus:
        caps,exact,_,banks,_=inventory(a.package)
        if tuple(caps)!=NARRATION or exact!=list(range(31,41)) or not banks:
            raise ValueError("Expected a Turbo+ package with speaker banks and 24 matching plans")
    if not a.package_only:
        install(a.package,a.bench_from,BUILD/"trial.txt" if a.trial else STATE)
