"""Compare candidate outputs to the same dynamic ONNX and unchanged iSTFT."""
import argparse
import json
from pathlib import Path
import numpy as np
import onnx
import onnxruntime as ort
from ai_edge_litert.interpreter import Interpreter
from mixed import HERE
ROOT=HERE.parents[1]
SHAPES=[[1,512,130],[1,22,7801],[1,128],[1,9103]]

def quality(y,ref):
    y=np.asarray(y,dtype=np.float64).ravel();ref=np.asarray(ref,dtype=np.float64).ravel()
    if y.shape!=ref.shape or not np.isfinite(y).all():return {"finite":False}
    l2=float(np.linalg.norm(y-ref)/np.linalg.norm(ref))
    return dict(finite=True,rel_l2=l2,snr_db=float(-20*np.log10(max(l2,1e-14))),
                max_abs=float(np.max(abs(y-ref))),cosine=float(np.dot(y,ref)/(np.linalg.norm(y)*np.linalg.norm(ref))))

def main():
    p=argparse.ArgumentParser()
    p.add_argument("names",nargs="+");p.add_argument("--split",choices=["dev","test"],default="dev")
    p.add_argument("--device",action="store_true",help="packed NCT FP32 device_outputs/<case>.f32")
    a=p.parse_args()
    full=onnx.load(ROOT/"models/kokoro-v1.0/onnx/model.onnx")
    end="/decoder/decoder/generator/conv_post/Conv_output_0"
    tail=onnx.utils.Extractor(full).extract_model([end],["waveform"]);del full
    so=ort.SessionOptions();so.intra_op_num_threads=4
    ses=ort.InferenceSession(tail.SerializeToString(),so,providers=["CPUExecutionProvider"])
    for name in a.names:
        if name=="base":path=ROOT/"vocoder/bucket-fold/late.tflite"
        elif (HERE/(name+".tflite")).is_file():path=HERE/(name+".tflite")
        else:path=HERE/name/"model.tflite"
        dest=HERE/name;dest.mkdir(exist_ok=True)
        if not a.device:
            try:lite=Interpreter(model_path=str(path),num_threads=4);lite.allocate_tensors()
            except Exception as ex: print(name,'interpreter-error',ex,flush=True);continue
        rows=[]
        for rec in json.loads((HERE/"corpus/manifest.json").read_text(encoding="utf-8")):
            if rec["split"]!=a.split:continue
            src=HERE/"corpus"/rec["id"];gold=np.load(src/"ref.npz")
            if a.device:
                output=np.fromfile(dest/"device_outputs"/(rec["id"]+".f32"),"<f4").reshape(1,22,7801)
            else:
                for i,d in enumerate(lite.get_input_details()):
                    v=np.fromfile(src/f"in{i}.f32","<f4").reshape(SHAPES[i])
                    if d["dtype"]==np.int8:
                        sc,z=d["quantization"];v=np.rint(v/sc+z).clip(-128,127).astype("i1")
                    lite.set_tensor(d["index"],v)
                lite.invoke();d=lite.get_output_details()[0];output=lite.get_tensor(d["index"])
                if output.dtype==np.int8:
                    sc,z=d["quantization"];output=(output.astype(np.float32)-z)*sc
            spec=output[:,:,:gold["segment"].shape[2]].copy()
            y=ses.run(["waveform"],{end:spec})[0]
            rows.append(dict(id=rec["id"],samples=y.size,segment=quality(spec,gold["segment"]),wave=quality(y,gold["wave"])))
        suffix="device" if a.device else "lite"
        (dest/f"{a.split}.{suffix}.json").write_text(json.dumps(rows,indent=2))
        print(name,a.split,suffix,[(x["id"],round(x["wave"].get("snr_db",-999),2)) for x in rows],flush=True)
if __name__=="__main__":main()
