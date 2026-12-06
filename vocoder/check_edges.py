"""Test bucket endpoints on cropped real tensors independently of duration prediction."""
import json
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from ai_edge_litert.interpreter import Interpreter

import bucket

ROOT=Path(__file__).resolve().parents[1]
DIR=ROOT/"vocoder/bucket-fold"


def main():
    meta=json.loads((DIR/"reference.json").read_text())
    a,s,style=[np.fromfile(DIR/f"input{i}.f32",dtype="<f4").reshape(sh)
               for i,sh in enumerate(meta["input_shapes"])]
    g=onnx.load(ROOT/"models/kokoro-v1.0/onnx/model.onnx")
    sub=onnx.utils.Extractor(g).extract_model(meta["inputs"],[meta["output"]])
    opts=ort.SessionOptions();opts.intra_op_num_threads=4
    ref=ort.InferenceSession(sub.SerializeToString(),sess_options=opts,providers=["CPUExecutionProvider"])
    lite=Interpreter(model_path=str(DIR/"late.tflite"),num_threads=4);lite.allocate_tensors()
    result={}
    for d in (1,2,64,65):
        tc=120*d+1
        inputs=[a[:,:,:2*d].copy(),s[:,:,:tc].copy(),style]
        tags=bucket.pack(*inputs)
        y=ref.run(None,dict(zip(meta["inputs"],inputs)))[0]
        for v,t in zip(lite.get_input_details(),tags,strict=True):
            lite.set_tensor(v["index"],t)
        lite.invoke()
        z=lite.get_tensor(lite.get_output_details()[0]["index"])[:,:,:tc]
        result[d]=float(np.linalg.norm(z-y)/np.linalg.norm(y))
        assert result[d]<0.02 and np.isfinite(z).all()
    # Odd first time, inconsistent second time, underflow and overflow.
    for da,ds in ((1,1),(2,2),(0,1),(132,7921)):
        try: bucket.pack(np.zeros((1,512,da),np.float32),np.zeros((1,22,ds),np.float32),style)
        except ValueError: pass
        else: raise AssertionError((da,ds))
    (DIR/"edge_checks.json").write_text(json.dumps({"cropped_real_inputs_relative_l2":result},indent=2)+"\n")
    print(result)

if __name__=="__main__": main()
