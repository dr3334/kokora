"""Evaluate the actual NPU tensor (or a TFLite candidate) through the unchanged iSTFT tail."""
import argparse
import json
from pathlib import Path
import sys
import wave

import numpy as np
import onnx
import onnxruntime as ort

ROOT = Path(__file__).resolve().parents[1]
OUT = "/decoder/decoder/generator/conv_post/Conv_output_0"


def summarize(actual, ref):
    d = actual.astype(np.float64) - ref
    norm = np.linalg.norm(d)
    return {"finite": bool(np.isfinite(actual).all()), "max_abs": float(np.max(np.abs(d))),
            "rmse": float(np.sqrt(np.mean(d*d))),
            "relative_l2": float(norm/np.linalg.norm(ref)),
            "snr_db": float(20*np.log10(np.linalg.norm(ref)/norm)) if norm else None,
            "cosine": float(np.vdot(ref.astype(np.float64),actual)/(np.linalg.norm(ref.astype(np.float64))*np.linalg.norm(actual.astype(np.float64))))}


def main():
    p=argparse.ArgumentParser();p.add_argument("folder",type=Path);p.add_argument("--raw",type=Path);args=p.parse_args()
    meta = json.loads((args.folder/"reference.json").read_text())
    model=onnx.load(ROOT/"models/kokoro-v1.0/onnx/model.onnx")
    tail=onnx.utils.Extractor(model).extract_model([OUT],["waveform"])
    opts=ort.SessionOptions();opts.intra_op_num_threads=4
    sess=ort.InferenceSession(tail.SerializeToString(),sess_options=opts,providers=["CPUExecutionProvider"])
    ref=np.fromfile(args.folder/"reference.f32",dtype="<f4").reshape(meta["shape_out"])
    if args.raw:
        actual=np.fromfile(args.raw,dtype="<f4").reshape(ref.shape)
        stage="device"
    else:
        from ai_edge_litert.interpreter import Interpreter
        lite=Interpreter(model_path=str(args.folder/"late.tflite"),num_threads=4)
        lite.allocate_tensors()
        shapes=meta["input_shapes"] if "input_shapes" in meta else [meta["shape_in"]]
        for i,(d,shape) in enumerate(zip(lite.get_input_details(),shapes,strict=True)):
            filename="input.f32" if len(shapes)==1 else f"input{i}.f32"
            x=np.fromfile(args.folder/filename,dtype="<f4").reshape(shape)
            lite.set_tensor(d["index"],x)
        lite.invoke()
        actual=lite.get_tensor(lite.get_output_details()[0]["index"])
        stage="lite"
    y=sess.run(None,{OUT:actual})[0]
    yref=sess.run(None,{OUT:ref})[0]
    golden=np.load(ROOT/"baseline/fixture/waveform.npy")
    assert y.shape==yref.shape==golden.shape
    result={"source":stage, "subgraph":summarize(actual,ref),"waveform_vs_same_tail":summarize(y,yref),
            "waveform_vs_baseline":summarize(y,golden),"shape":list(y.shape)}
    print(json.dumps(result,indent=2))
    (args.folder/(stage+"_quality.json")).write_text(json.dumps(result,indent=2)+"\n")
    with wave.open(str(args.folder/(stage+".wav")),"wb") as fh:
        fh.setparams((1,2,24000,0,"NONE","not compressed"))
        fh.writeframes(np.rint(np.clip(y,-1,1)*32767).astype("<i2").tobytes())


if __name__=="__main__":main()
