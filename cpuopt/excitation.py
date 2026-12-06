"""Collect the real excitation signal from the unmodified CPU graph for the DFT probe."""
from pathlib import Path
import numpy as np
import onnx
import onnxruntime as ort

R=Path(__file__).resolve().parents[1]
src=onnx.load(R/"models/kokoro-v1.0/onnx/model.onnx")
st,=[n for n in src.graph.node if n.op_type=="STFT"]
xs=[st.input[0],st.output[0]]
infos={v.name:v for v in src.graph.value_info}
src.graph.output.extend(infos[x] for x in xs)
opt=ort.SessionOptions(); opt.intra_op_num_threads=4
s=ort.InferenceSession(src.SerializeToString(),opt,providers=["CPUExecutionProvider"])
args={v.name:np.load(R/"baseline/fixture"/(v.name+".npy")) for v in s.get_inputs()}
e,c=s.run(xs,args)
d=R/"cpuopt/build/npu65"; assert e.shape==(1,39020) and c.shape==(1,7801,11,2)
e.astype("<f4").tofile(d/"excitation.f32"); c.astype("<f4").tofile(d/"cpu_complex.f32")
