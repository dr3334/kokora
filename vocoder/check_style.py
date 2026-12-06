"""Verify runtime style sensitivity and measure the Sin-fold range on the actual fused graph."""
import argparse
import json
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from ai_edge_litert.interpreter import Interpreter

ROOT = Path(__file__).resolve().parents[1]


def main():
    p=argparse.ArgumentParser()
    p.add_argument("folder", type=Path, nargs="?", default=ROOT/"vocoder/fused-fold")
    args=p.parse_args();d=args.folder
    meta=json.loads((d/"reference.json").read_text())
    keys, shapes=meta["inputs"],meta["input_shapes"]
    arrays=[np.fromfile(d/f"input{i}.f32",dtype="<f4").reshape(sh) for i,sh in enumerate(shapes)]
    model=onnx.load(ROOT/"models/kokoro-v1.0/onnx/model.onnx")
    sub=onnx.utils.Extractor(model).extract_model(keys,[meta["output"]])
    # Return per-stage maxima instead of materializing all temporal activations.
    scalar_names=[]
    arg_names=[n.input[0] for n in sub.graph.node if n.op_type=="Sin"]
    for i,v in enumerate(arg_names):
        absname=f"range_abs_{i}";mxname=f"range_max_{i}"
        sub.graph.node.extend([onnx.helper.make_node("Abs",[v],[absname]),
                               onnx.helper.make_node("ReduceMax",[absname],[mxname],keepdims=0)])
        sub.graph.output.append(onnx.helper.make_tensor_value_info(mxname,onnx.TensorProto.FLOAT,[]))
        scalar_names.append(mxname)
    opts=ort.SessionOptions();opts.intra_op_num_threads=4
    ref=ort.InferenceSession(sub.SerializeToString(),sess_options=opts,providers=["CPUExecutionProvider"])
    lite=Interpreter(model_path=str(d/"late.tflite"),num_threads=4);lite.allocate_tensors()
    # Hold acoustic inputs constant; change genuine voice-bank decoder half only.
    # This tests the independent 3rd port, not an end-to-end second utterance.
    bank=np.fromfile(ROOT/"models/kokoro-v1.0/voices/af_heart.bin",dtype="<f4").reshape(-1,1,256)
    np.testing.assert_array_equal(arrays[2],bank[14,:,:128])
    results={}
    for row in (14,50):
        arrays[2]=bank[row,:,:128]
        y,*maxima=ref.run([meta["output"],*scalar_names],dict(zip(keys,arrays)))
        for inp,arr in zip(lite.get_input_details(),arrays):
            lite.set_tensor(inp["index"],arr)
        lite.invoke();z=lite.get_tensor(lite.get_output_details()[0]["index"])
        if row==14: base=y
        results[row]={"max_abs_sin_arg":float(max(maxima)), "fold_bound":float(16*np.pi),
                      "above_bound":{k:float(v) for k,v in zip(arg_names,maxima) if float(v)>16*np.pi},
                      "terms_over_bound":sum(float(i)>16*np.pi for i in maxima),
                      "style_effect_l2_vs_row14":float(np.linalg.norm(y-base)/np.linalg.norm(base)),
                      "lite_relative_l2_vs_same_style":float(np.linalg.norm(z-y)/np.linalg.norm(y))}
        assert np.isfinite(z).all() and results[row]["lite_relative_l2_vs_same_style"]<0.01
    assert results[50]["style_effect_l2_vs_row14"]>0.001
    print(results);(d/"style_check.json").write_text(json.dumps(results,indent=2)+"\n")

if __name__=="__main__": main()
