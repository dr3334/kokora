"""Board experiment in its own mktemp directory; no deployment files are replaced."""
import argparse,json,re,shlex,subprocess,sys
from pathlib import Path
import numpy as np
import onnx
from ai_edge_litert.interpreter import Interpreter
from mixed import HERE
from evaluate import SHAPES,quality
ROOT=HERE.parents[1]
P=HERE/"phone";P.mkdir(exist_ok=True)
def adb(*args):
    return subprocess.run(["adb",*map(str,args)],encoding="utf-8",capture_output=True,check=True).stdout.strip()
def shell(s):return adb("shell",s)
def main():
    p=argparse.ArgumentParser();p.add_argument("--prepare",action="store_true")
    p.add_argument("--segment",nargs="+");p.add_argument("--whole",nargs="+");p.add_argument("--runs",type=int,default=4)
    args=p.parse_args()
    cases=[x["id"] for x in json.loads((HERE/"corpus/manifest.json").read_text(encoding="utf-8")) if x["split"]=="test"]
    if args.prepare:
        sys.path.insert(0,str(ROOT/"hybrid"))
        from guard_vocoder import guard
        model=onnx.load(ROOT/"models/kokoro-v1.0/onnx/model.onnx")
        guard(model,ROOT/"vocoder/bucket-fold",bind_style=False,bucket_min=1)
        onnx.save(model,P/"bucket.onnx")
        remote=shell("mktemp -d /data/local/tmp/kokoro.quantgen.XXXXXX")
        assert re.fullmatch(r"/data/local/tmp/kokoro\.quantgen\.[a-zA-Z0-9]+",remote)
        (P/"remote.txt").write_text(remote)
        for dest,src in {"bucket.onnx":P/"bucket.onnx","cpu.onnx":ROOT/"models/kokoro-v1.0/onnx/model.onnx",
                         "libonnxruntime.so":ROOT/"hybrid/build/jni/arm64-v8a/libonnxruntime.so","kokora":ROOT/"hybrid/build/kokora",
                         "dla_run":ROOT/"device/bin/dla_run"}.items():
            adb("push",src,remote+"/"+dest)
        shell(f"chmod 755 {remote}/kokora {remote}/dla_run")
        for case in cases:
            adb("push",HERE/"corpus"/case,remote+"/")
        print('staged',remote,flush=True)
    remote=(P/"remote.txt").read_text().strip()
    if not re.fullmatch(r"/data/local/tmp/kokoro\.quantgen\.[a-zA-Z0-9]+",remote):raise ValueError(remote)
    def execute(cmd):return shell("cd "+remote+" && LD_LIBRARY_PATH=. taskset f0 "+shlex.join(cmd))
    def source(name):
        if name=="base":return ROOT/"vocoder/bucket-fold/late.dla"
        if name=="reciprocal-strict":return HERE/"reciprocal-strict.dla"
        return HERE/name/"model.dla"
    for name in args.segment or []:
        dest=HERE/name/"device_outputs";dest.mkdir(exist_ok=True,parents=True)
        adb("push",source(name),remote+"/"+name+".dla")
        quant=name=="reciprocal-strict"
        if quant:
            lite=Interpreter(model_path=str(HERE/(name+".tflite")))
        for case in cases:
            paths=[]
            for i,shape in enumerate(SHAPES):
                rel=f"{case}/in{i}.f32"
                if quant:
                    d=lite.get_input_details()[i];sc,z=d["quantization"]
                    ar=np.fromfile(HERE/"corpus"/rel,"<f4")
                    qw=np.clip(np.rint(ar/sc)+z,-128,127).astype("i1")
                    tmp=P/f"{case}_{i}.i8";qw.tofile(tmp);rel=case+"/in"+str(i)+".i8";adb("push",tmp,remote+"/"+rel)
                paths.append(rel)
            run=execute(["./dla_run",name+".dla","1","3",*paths,"segment.out"])
            (dest/(case+".log")).write_text(run+"\n");out=dest/(case+".f32");adb("pull",remote+"/segment.out",out)
            if quant:
                raw=out.with_suffix(".i8");out.replace(raw)
                sc,z=lite.get_output_details()[0]["quantization"];((np.fromfile(raw,"i1").astype("<f4")-z)*sc).tofile(out)
        print("segment",name,"done",flush=True)
    names=args.whole or []
    if not names:return
    data={}
    for name in ["cpu",*names]:
        out=P/name;out.mkdir(exist_ok=True)
        if name!="cpu":adb("push",source(name),remote+"/"+name+".dla");shell(f"cd {remote} && ln -sf {name}.dla bucket.dla")
        # Warm session quality on separate utterances, one NPU run or zero for CPU.
        for case in cases:
            log=execute(["./kokora","cpu" if name=="cpu" else "bucket",case,"wave.f32","1","0","4"])
            (out/(case+".log")).write_text(log+"\n");adb("pull",remote+"/wave.f32",out/(case+".f32"))
        print("whole quality",name,flush=True)
    for b,name in enumerate([*names,*reversed(names)]):
        shell(f"cd {remote} && ln -sf {name}.dla bucket.dla")
        log=execute(["./kokora","bucket",cases[0],"wave.f32",str(args.runs),"2","4"])
        (P/f"{b:02d}-{name}.jsonl").write_text(log+"\n")
        samples=[json.loads(s) for s in log.splitlines() if s.startswith("{")]
        data.setdefault(name,[]).extend([d for d in samples if d.get("iteration",-1)>=0])
        print("timed",b,name,flush=True)
    result={}
    for name,logs in data.items():
        wave={}
        for case in cases:
            y=np.fromfile(P/name/(case+".f32"),"<f4");ref=np.fromfile(P/"cpu"/(case+".f32"),"<f4")
            wave[case]=quality(y,ref)
        times=[x["ms"] for x in logs];npu=[x["npu_ms"] for x in logs]
        result[name]={"n":len(times),"whole_ms_p50":float(np.median(times)),"whole_ms_p95":float(np.percentile(times,95)),
                      "npu_ms_p50":float(np.median(npu)),"npu_runs":sorted({x["npu_runs"] for x in logs}),
                      "logical_bytes":sorted({x["input_bytes"]+x["output_bytes"] for x in logs}),"wave_vs_phone_cpu":wave}
    (P/"result.json").write_text(json.dumps(result,indent=2))
    print({k:v["whole_ms_p50"] for k,v in result.items()},flush=True)

if __name__=="__main__":main()
