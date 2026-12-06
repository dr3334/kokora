"""Make two real-input fixtures either side of the five-second dispatch boundary."""
import json
from pathlib import Path
import numpy as np
import onnx
import onnxruntime as ort
ROOT=Path(__file__).resolve().parents[1]
src=ROOT/"vocoder/bucket200-fold-fp16io/long"
m=onnx.load(ROOT/"models/kokoro-v1.0/onnx/model.onnx")
name="/encoder/predictor/ReduceSum_output_0"
v=next(v for v in m.graph.value_info if v.name==name)
del m.graph.output[:];m.graph.output.append(v)
opts=ort.SessionOptions();opts.intra_op_num_threads=4;opts.log_severity_level=3
s=ort.InferenceSession(m.SerializeToString(),opts,providers=["CPUExecutionProvider"])
feed={"input_ids":np.fromfile(src/"input_ids.bin","<i8")[None,:],
      "speed":np.ones(1,np.float32),"style":np.fromfile(src/"style.bin","<f4")[None,:]}
logits=s.run(None,feed)[0]
speeds=np.linspace(.4,.8,40001,dtype=np.float32)
counts=np.maximum(1,np.rint(logits.ravel()[None,:]/speeds[:,None])).sum(axis=1)
for d in [200,201]:
    eligible=speeds[counts==d];speed=eligible[len(eligible)//2]
    folder=ROOT/"hybrid/build"/f"edge{d}";folder.mkdir(exist_ok=True)
    for k,v in feed.items():(np.array([speed],"<f4") if k=="speed" else v).tofile(folder/(k+".bin"))
    print(json.dumps(dict(d=d,speed=float(speed))))
