"""Create the long, real-voice input used to exercise the 5-second candidate."""
from pathlib import Path
import json

import numpy as np
import onnxruntime as ort

ROOT=Path(__file__).resolve().parents[1]
directory=ROOT/"vocoder/bucket200-fold-fp16io/long"
directory.mkdir(parents=True,exist_ok=True)
phon="həlˈoʊ wˈɜɹld. ɡʊd mˈɔɹnɪŋ. hˌaʊ kʊd aɪ nˈoʊ?"
speed=.85
bank=np.fromfile(ROOT/"models/kokoro-v1.0/voices/af_heart.bin",dtype="<f4").reshape(-1,1,256)
vocab=json.loads((ROOT/"models/kokoro-v1.0/tokenizer.json").read_text())["model"]["vocab"]
inputs={"input_ids":np.array([[0,*[vocab[c] for c in phon],0]],dtype="<i8"),"style":bank[len(phon)],"speed":np.array([speed],dtype="<f4")}
opts=ort.SessionOptions();opts.intra_op_num_threads=4
sess=ort.InferenceSession(str(ROOT/"models/kokoro-v1.0/onnx/model.onnx"),sess_options=opts,providers=["CPUExecutionProvider"])
wave=sess.run(None,inputs)[0]
duration=wave.shape[1]//600
assert 128<duration<=200 and wave.shape[1]==duration*600
for k,v in inputs.items(): v.tofile(directory/(k+".bin"))
np.save(directory/"waveform",wave)
data={"text":"Hello world. Good morning. How could I know?","phonemes":phon,"tokens":inputs["input_ids"].size,
      "voice_row":len(phon),"speed":speed,"d":duration,"samples":wave.shape[1],"sample_rate":24000,"ort":ort.__version__}
(directory/"fixture.json").write_text(json.dumps(data,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
print(data)
