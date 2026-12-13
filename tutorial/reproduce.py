"""Isolated Turbo+ build. The source tree is read-only; only .repro is populated."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess as sp
import sys
from datetime import datetime
import re
from tempfile import TemporaryDirectory

REPO = Path(__file__).resolve().parents[1]
Z = Path("experiments/kokoro-v1.1-zh")
F = Z / "fast"
U = F / "turbo"
B = U / "build"
CAPS = [32,48,65,80,100,116,128,144,160,176,192,200,216,240]
EXACT = list(range(31,41))
# Source only: never seed the lab with compiled graphs, audio, logs or phone state.
INPUTS = {
    "models/kokoro-v1.0": "sources.json tokenizer.json",
    "hybrid": "*.py *.h *.cc build.ps1",
    "device": "*.h neuron_session.cpp compile_dla.sh",
    "cpuopt": "*.py *.h", "segmentation": "*.py *.h", "encoder": "*.py",
    "waveopt": "build.py", "vocoder": "*.py",
    "experiments/p6-p11": "*.h p11/stream_main.cc",
    "experiments/p12": "prepare.py",
    Z: "*.py release-abi.json titan-cases.json source/*.py source/modelscope-files.json source/config.json source/README.md export/*.py fixtures/*.py",
    F: "*.py *.cc *.h build.ps1 slim/*.py voices/make_cases.py voices/cases.json long800/text.txt",
    U: "*.py *.cc *.h linear/*.py linear/*.h samples.json readings-*.json casting/review.json",
}

def run(*args, **kwargs):
    print(">", *args, flush=True)
    sp.run(list(map(str,args)), check=True, **kwargs)

def py(*args, python=sys.executable):
    run(python, "-X", "utf8", "-B", *args)

def dump(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")

def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))

def init(work):
    work.mkdir(parents=True)
    for folder, patterns in INPUTS.items():
        for pattern in patterns.split():
            for p in (REPO / folder).glob(pattern):
                dest = work / p.relative_to(REPO)
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(p, dest)
    for pattern in ("source/*.pth","fixtures/voices/*.pt","fast/voices/*.pt"):
        for p in (REPO/Z).glob(pattern):
            dest = work / p.relative_to(REPO)
            dest.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(p, dest)

def prepare(a):
    if a.onnx:
        shutil.copyfile(a.onnx, Z/"export/model.onnx")
    else:
        py(Z/"source/fetch.py")
        model = Path("models/kokoro-v1.0/onnx/model.onnx")
        meta, = (r for r in read(model.parents[1]/"sources.json") if r["file"]=="onnx/model.onnx")
        model.parent.mkdir(parents=True)
        if (REPO/model).is_file():
            shutil.copyfile(REPO/model,model)
        else:
            run("curl.exe","-fL","--retry","3","-o",model,meta["url"])
        if model.stat().st_size != meta["bytes"]:
            raise ValueError("Incomplete v1.0 topology ONNX")
        py(Z/"export/transplant.py")
    py(Z/"fixtures/fetch_voices.py")
    py(Z/"fixtures/prepare.py", "--zh-only", python=a.front)
    py(Z/"fixtures/select_buckets.py", "--manifest", Z/"fixtures/manifest-zh.json")
    for cap in (32,65,128,200):
        expected = read(Z/"titan-cases.json")[f"d{cap}"]
        actual = read(Z/f"fixtures/buckets/d{cap}/fixture.json")
        if any(expected[k]!=actual[k] for k in ("text","voice","speed","d")):
            raise ValueError(f"Fixture D{cap} changed; check source, voice and frontend versions")
    py(F/"voices/make_cases.py", python=a.front)
    if not a.six:
        py(U/"catalog.py", python=a.front)
    split_graph(a)

def split_graph(a):
    B.mkdir(parents=True,exist_ok=True)
    for path in (Z/"np7-candidate", B/"half-src", B/"narrow", F/"build/smp"):
        path.mkdir(parents=True)
    # D65's cut metadata builds the prefix. D200 supplies the stock half-I/O graph.
    for cap in (65,200):
        py(Z/"build_np7.py", "--bucket",cap, "--model", Z/"export/model.onnx",
           "--fixture",Z/"fixtures/buckets/d32/onnx", "--abi",Z/"release-abi.json",
           "--out",Z/"np7-candidate")
    py(F/"slim/build.py","--extra",160,"--out",F/"slim/build/five.onnx")
    py(F/"slim/check.py",F/"slim/build/five.onnx")
    py(F/"slim/split.py")
    dump(Path("prepared.json"), {"voices":6 if a.six else 100})

def wsl(*args, capture=False):
    args = [v.as_posix() if isinstance(v, Path) else v for v in args]
    cmd=["wsl","-d",os.environ["KOKORA_WSL"],"--exec",*map(str,args)]
    if capture:
        return sp.check_output(cmd,encoding="utf8").strip()
    run(*cmd)

def toolchain(a):
    host = a.sdk / "neuron_sdk/host"
    linux = wsl("wslpath","-a","-u",str(host), capture=True)
    os.environ["KOKORA_NP_HOST"] = linux
    for tool in ("ncc-tflite","extract-shared"):
        wsl("test","-x",linux+"/bin/"+tool)
    wsl("g++","--version")
    if not (a.ndk/"toolchains/llvm/prebuilt/windows-x86_64/bin/clang++.exe").is_file():
        raise FileNotFoundError("Missing Windows NDK clang++")

def compile_plans(a):
    toolchain(a)
    py(U/"decoder.py","--spectrum","--source-only",*CAPS)
    # Each DLA is committed only after the compiler exits successfully.
    for folder, caps, cmd in [
        ("spectra-bw", CAPS, [U/"compile.py","bw","--source","spectra"]),
        ("full", EXACT, [U/"dense.py","--compile-to",B/"full"]),
    ]:
        for cap in caps:
            dest = B/folder/f"generator_{cap}.dla"
            if not dest.is_file() or not dest.stat().st_size:
                py(*cmd,cap)
    share()

def share():
    order = [116, *(d for d in CAPS if d!=116)]
    if not (B/"plus").exists():
        with TemporaryDirectory(dir=B) as td:
            temp = Path(td).resolve().relative_to(Path.cwd())/"plus"
            wsl("env","NEURON_SDK_HOST="+os.environ["KOKORA_NP_HOST"],"python3",U/"share.py",
                B/"spectra-bw",temp,"--caps",*order,"--dense",B/"full","--exact",*EXACT)
            temp.rename(B/"plus")
    wsl("g++","-std=c++17",U/"check_plans.cc","-o",B/"check_plans")
    dump(Path("compiled.json"), {"caps":CAPS,"exact":EXACT})


LIB = Path("hybrid/build/jni/arm64-v8a/libonnxruntime.so")
PIPE = F/"slim/build/pipeline"
FIVE = B/"five"

def native(a):
    common = ["-Ndk",a.ndk,"-Sdk",a.sdk]
    run("pwsh","-NoProfile","-File","hybrid/build.ps1",*common,"-OrtAar",a.aar)
    run("pwsh","-NoProfile","-File",F/"build.ps1",*common,"-Python",sys.executable,
        "-Linear","-OutDir",B/"plus-bin")


def device():
    sys.path.insert(0,str(U.resolve()))
    from measure import cooling
    from stage import titan, adb
    titan()
    thermal = cooling.parse(adb("shell","dumpsys thermalservice"))
    if not cooling.ready(thermal):
        raise RuntimeError(f"Let the phone cool down before retrying: {thermal}")
    return adb

def export_device(a):
    from contextlib import contextmanager
    adb = device()
    from stage import stage_path
    from install import push_input
    from verify_np7 import route
    from measure import CASES

    @contextmanager
    def scratch():
        dest = stage_path(adb("shell","mktemp -d /data/local/tmp/zh11.fast.XXXXXX"))
        try:
            adb("push",LIB,dest+"/")
            yield dest
        finally:
            adb("shell",f"rm -rf {stage_path(dest)}")

    FIVE.mkdir(exist_ok=True)
    if not (FIVE/"exported.json").exists():
        with scratch() as dest:
            adb("push",B/"plus-bin/stream",PIPE/"prefix.onnx",dest+"/")
            adb("shell",f"cd {dest} && chmod 700 stream && LD_LIBRARY_PATH=. taskset f0 ./stream export-prefix - - 1")
            for name in ("packed.onnx","packed.data"):
                adb("pull",dest+"/"+name,FIVE/name)
        dump(FIVE/"exported.json",{"runtime":"arm64"})
    ref = Z/"titan-zh-01"
    ref.mkdir(exist_ok=True)
    if not (ref/"complete.json").exists():
        py(REPO/"tutorial/cpu_graph.py")
        with scratch() as dest:
            adb("push","hybrid/build/kokora",FIVE/"smart.onnx",dest+"/")
            adb("shell",f"chmod 700 {dest}/kokora")
            for key,case in CASES.items():
                push_input(dest,key,Z/case["smart"])
                output = adb("shell",f"cd {dest} && LD_LIBRARY_PATH=. KOKORA_TIMING=1 "
                             f"taskset f0 ./kokora smart {key} output.f32 1 0 4")
                row, = [json.loads(s) for s in output.splitlines() if '"job"' in s]
                cuts,_ = route(row,cpu=True)
                print("CPU",key,cuts,flush=True)
                dump_file = ref/f"{key}-cpu-0.f32"
                dump_file.with_suffix(".log").write_text(json.dumps(row)+"\n")
                adb("pull",dest+"/output.f32",dump_file)
        dump(ref/"complete.json", list(CASES))

def prefix():
    for script,src,dst,opts in [
        ("clean_export.py","packed","clean",False),
        ("slim/loop.py","clean","loop",True),
        ("prime.py","loop","ready",False),
    ]:
        x,y=FIVE/(src+".onnx"),FIVE/(dst+".onnx")
        if not y.exists():
            py(F/script,*(["--source",x,"--out",y] if opts else [x,y]))
    if not (B/"raw/template.onnx").exists():
        py(U/"prefix.py",FIVE/"ready.onnx",FIVE/"packed.data",PIPE/"tail.onnx",B/"raw")
    if not (B/"slimlin/ready.onnx").exists():
        py(U/"linear/models.py","--slim","--out",B/"slimlin")
    if not (B/"slimlin/narrate.onnx").exists():
        py(U/"narrate.py",B/"slimlin/ready.onnx",B/"slimlin/narrate.onnx")


def assemble():
    folder = B/"plus"
    if not (folder/"tail.onnx").exists():
        py(U/"graphs.py",B/"raw/template.onnx",folder/"tail.onnx","--uniform",*CAPS,
           "--bank","--exact",*EXACT,"--weights",folder/"weights.bin")
    py(U/"check_selector.py",folder,"--native",B/"check_plans")
    release = B/"release2"
    if not release.exists():
        opts = ["--plus"] if read(Path("prepared.json"))["voices"] == 100 else [
            "--package",release,"--tail",folder,"--binary",B/"plus-bin/stream"]
        py(U/"install.py",*opts,"--assemble","--package-only")

def verify():
    import numpy as np
    adb = device()
    from install import push_input
    from measure import CASES, get_case, validate, compare, pcm16, sound
    from stage import stage_path
    dest = stage_path((B/"stage.txt").read_text().strip())
    checks = {}
    with TemporaryDirectory() as tmp:
        out = Path(tmp)
        for key,case in CASES.items():
            _,ref,cuts = get_case(key)
            if key!="d65" and adb("shell",f"test -d {dest}/{key} && echo yes || echo no")=="no":
                push_input(dest,key,Z/case["smart"])
            log = adb("shell",f"cd {dest}/turbo && LD_LIBRARY_PATH=.. taskset f0 "
                      f"../stream pipe ../{key} ../test 2")
            rows = [json.loads(s) for s in log.splitlines()]
            if [r["i"] for r in rows] != [0,1]:
                raise ValueError(log)
            for row in rows:
                validate(row,cuts,CAPS,EXACT)
            for ext in (".f32",".pcm16"):
                adb("pull",dest+"/test"+ext,out)
            y = np.fromfile(out/"test.f32","<f4")
            q = compare(ref,y,[d for _,_,d in cuts])
            if not q["passes"] or pcm16(y).tobytes() != (out/"test.pcm16").read_bytes():
                raise ValueError(f"{key}: {q}")
            sound(str(Path.cwd()/f"{key}.wav"),y)
            checks[key] = dict(cuts=cuts,quality=q,requests=rows)
            print(key, [p["archive"] for p in rows[1]["parts"]], q["samples"], q["snr_db"],flush=True)
    adb("shell",f"cd {dest} && rm test.f32 test.pcm16")
    dump(Path("verified.json"),checks)
    print("PASS:",Path("verified.json").resolve())

def workspace(name):
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,47}",name):
        raise ValueError("Use letters, digits, underscores or hyphens for -Run")
    return REPO/".repro"/name

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",type=str.lower,choices=["prepare","compile","finish","install","verify","speak","build"])
    parser.add_argument("--run",default="lab")
    for name in ("front","sdk","ndk","aar","onnx","output"):
        parser.add_argument("--"+name,type=lambda s: Path(s).resolve())
    parser.add_argument("--voice",default="zm_010")
    parser.add_argument("--text",default="请坐，我给你倒杯水。")
    parser.add_argument("--narrate",action="store_true")
    parser.add_argument("--six",action="store_true")
    a = parser.parse_args()
    work = workspace(a.run)
    if a.mode in ("prepare","build"):
        if work.exists():
            parser.error("Workspace exists. Use the next phase or specify another -Run.")
        if a.onnx and not a.onnx.is_file():
            parser.error("Expected the exported Kokoro v1.1-zh ONNX")
        init(work)
    if not work.is_dir():
        parser.error("Run Prepare first with the same -Run")
    os.chdir(work)
    phases = ["prepare","compile","finish","install","speak"] if a.mode=="build" else [a.mode]
    for phase in phases:
        print(f"=== {phase}: {work} ===",flush=True)
        if phase == "prepare":
            prepare(a)
            continue
        if not Path("prepared.json").is_file():
            parser.error("Prepare did not finish")
        if phase == "compile":
            compile_plans(a)
        elif phase == "finish":
            if not Path("compiled.json").is_file():
                parser.error("Run Compile first")
            device()
            native(a)
            export_device(a)
            prefix()
            assemble()
        elif phase in ("install","verify"):
            if phase == "install":
                device()
                py(U/"install.py","--plus")
            verify()
        elif phase == "speak":
            output = a.output or work/datetime.now().strftime("speech-%Y%m%d-%H%M%S.wav")
            if not re.fullmatch(r"z[fm]_\d{3}",a.voice) or not (B/f"release2/voices/{a.voice}.bin").is_file():
                parser.error("Select a voice present in this package")
            py(F/"speak.py",a.text,output,"--turbo","--voice",a.voice,
               *(["--narrate"] if a.narrate else []),python=a.front)
            print("WAV:",output)

if __name__ == "__main__":
    main()
