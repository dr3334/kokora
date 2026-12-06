"""Run the isolated P11 Android experiment; leave prior deployments read-only."""
from argparse import ArgumentParser
import hashlib
import json
from pathlib import Path
import re
import shlex
import subprocess
import sys

H = Path(__file__).resolve().parent
R = H.parents[2]
P0 = R / "experiments/p0-ort-offline-20261206"
sys.path.insert(0,str(R/"hybrid"))
from synthesize import make_inputs, MODEL
from package_config import ARCHIVES, SMART_PCM

def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()

def main():
    a=ArgumentParser(description=__doc__)
    a.add_argument("--dest",type=Path,required=True)
    a.add_argument("--serial")
    a.add_argument("--reuse",default="/data/local/tmp/kokora.p0p5.V3IhLD/offline")
    a.add_argument("--runs-per-block",type=int,default=15)
    a.add_argument("--smoke",action="store_true",help="Use a separate destination; not performance evidence")
    a=a.parse_args()
    if not a.smoke and a.runs_per_block<15:
        raise ValueError("Require ≥30 runs/condition across two blocks")
    if not re.fullmatch(r"/data/local/tmp/kokora\.p0p5\.[A-Za-z0-9]+/offline", a.reuse):
        raise ValueError("Only a previous isolated offline deploy may be reused")
    adb=["adb"]+(["-s",a.serial] if a.serial else [])
    a.dest.mkdir(parents=True)
    dest=a.dest.resolve()
    cmd_log=dest/"commands.jsonl"
    def call(*args):
        argv=adb+list(map(str,args))
        with cmd_log.open("a",encoding="utf-8") as log:
            log.write(json.dumps(argv)+"\n")
        p=subprocess.run(argv,capture_output=True,text=True,encoding="utf-8",timeout=210)
        if p.returncode:
            raise RuntimeError(f"{argv!r} -> {p.returncode}\n{p.stdout}{p.stderr}")
        return p.stdout
    def shell(line):
        return call("shell","-T",line)
    def q(*args):
        return shlex.join(list(map(str,args)))
    def pull(remote,local):
        call("pull",remote,local)
    def push(local,remote):
        call("push",local,remote)
    platform=shell("getprop ro.board.platform").strip()
    if platform!="mt6897":
        raise RuntimeError("Expected MT6897")
    voice=MODEL/"voices/af_heart.bin"
    phrase=json.loads((R/"vocoder/bucket200-fold-fp16io/long/fixture.json").read_text(encoding="utf8"))["phonemes"]
    text=phrase+" "+phrase
    (dest/"fixture.json").write_text(json.dumps({
        "phonemes":text,"text":"Hello world. Good morning. How could I know? "*2,
        "speed":1.0,"voice":"af_heart","inputs":"Kokoro phonemes; 24 kHz mono"
    },ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    make_inputs(text,voice,1.0,dest/"fixture",smart=True)
    remote=shell("mktemp -d /data/local/tmp/kokora.p11.XXXXXX").strip()
    if not re.fullmatch(r"/data/local/tmp/kokora\.p11\.[A-Za-z0-9]+",remote):
        raise RuntimeError("Invalid P11 scratch path")
    manifest={}
    def archive(local,name,reused=""):
        digest=sha(local)
        path=f"{remote}/{name}"
        link=""
        if reused:
            got=shell(f"if test -f {q(reused)}; then {q('sha256sum',reused)}; fi").split()
            if got and got[0]==digest:
                shell(q("ln","-s",reused,path))
                link=reused
        if not link:
            push(local,path)
            got=shell(q("sha256sum",path)).split()
            if not got or got[0]!=digest:
                raise RuntimeError(f"Device checksum mismatch: {name}")
        manifest[name]={"local":str(local.relative_to(R)),"bytes":local.stat().st_size,
                        "sha256":digest,"read_only_device_link":link or None}
    try:
        (dest/"device.txt").write_text(shell(
            "getprop ro.product.model; getprop ro.board.platform; getprop ro.hardware; getprop ro.build.version.sdk; uname -m; df -h /data"
        ),encoding="utf-8")
        archive(P0/"kokora", "p0-cli", a.reuse+"/native")
        archive(P0/"smart-optimized.onnx","verified.onnx",a.reuse+"/smart-verified.onnx")
        archive(R/"hybrid/build/jni/arm64-v8a/libonnxruntime.so","libonnxruntime.so",a.reuse+"/libonnxruntime.so")
        for D,folder in ARCHIVES.items():
            local=R/(SMART_PCM[D] if D in SMART_PCM else "vocoder/"+folder+"/late.dla")
            name=f"generator_{D}.dla"
            archive(local,name,a.reuse+"/"+name)
        archive(voice,"af_heart.bin",a.reuse+"/../af_heart.bin")
        archive(H/"build/p11-stream","p11-stream")
        for f in sorted((dest/"fixture").iterdir()):
            manifest[str(f.relative_to(dest))]={"bytes":f.stat().st_size,"sha256":sha(f)}
        (dest/"manifest.json").write_text(json.dumps(manifest,indent=2)+"\n",encoding="utf-8")
        push(dest/"fixture",remote+"/")
        # chmod only P11-owned files, never chmod through a read-only link.
        names=["p11-stream"]+(["p0-cli"] if not manifest["p0-cli"]["read_only_device_link"] else [])
        shell(q("chmod","700",*(f"{remote}/{name}" for name in names)))
        env="LD_LIBRARY_PATH=. KOKORA_USE_ORT=./verified.onnx KOKORA_VOICE=./af_heart.bin"
        run=f"cd {remote} && {env} taskset f0"
        raw=shell(run+" ./p0-cli smart fixture p0-reference.f32 1 0 4")
        (dest/"p0-reference.jsonl").write_text(raw,encoding="utf-8")
        pull(remote+"/p0-reference.f32",dest/"p0-reference.f32")
        counts=1 if a.smoke else a.runs_per_block
        warm=0 if a.smoke else 2
        order=("batch","stream","short") if a.smoke else ("batch","stream","short","short","stream","batch")
        for i,mode in enumerate(order):
            stem=f"{i}-{mode}"
            battery=shell("dumpsys battery")
            (dest/f"{stem}.temp-before.txt").write_text(battery,encoding="utf-8")
            raw=shell(f"{run} ./p11-stream {mode} fixture {stem} {counts} {warm}")
            (dest/f"{stem}.jsonl").write_text(raw,encoding="utf-8")
            (dest/f"{stem}.temp-after.txt").write_text(shell("dumpsys battery"),encoding="utf-8")
            for ext in ("f32","pcm16"):
                pull(remote+f"/{stem}.{ext}",dest/f"{stem}.{ext}")
            print(stem,"ok",flush=True)
    finally:
        # Android tmp subtree only; compare creation pattern above.
        shell(q("rm","-r","--",remote))

if __name__=="__main__":
    main()
