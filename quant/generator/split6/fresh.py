"""Two new never-calibrated voices/phrases, acquired only after candidate selection."""
from pathlib import Path
import json,sys
import numpy as np
import onnxruntime as ort
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
sys.path.insert(0,str(ROOT/"hybrid"))
from synthesize import make_inputs

def main():
    assert json.loads((HERE/"selection.json").read_text())["candidate"]=="fc_noise0"
    items=[("new0","Take care.","tˈeɪk kˈɛɹ.",1.25,"af_nicole"),("new1","Is that so?","ɪz ðæt sˈoʊ?",1.35,"am_fenrir")]
    opts=ort.SessionOptions();opts.intra_op_num_threads=4
    sess=ort.InferenceSession(str(ROOT/"models/kokoro-v1.0/onnx/model.onnx"),sess_options=opts,providers=["CPUExecutionProvider"])
    result=[]
    for cid,text,ph,speed,voice in items:
        dest=HERE/cid;make_inputs(ph,HERE.parent/"voices"/(voice+".bin"),speed,dest)
        inputs={k:np.fromfile(dest/(k+".bin"),"<i8" if k=="input_ids" else "<f4").reshape(1,-1) for k in ("input_ids","speed","style")}
        inputs["speed"]=inputs["speed"].ravel()
        y=sess.run(None,inputs)[0]; d=y.size//600
        assert 1<=d<=65 and y.size==600*d
        result.append(dict(case=cid,text=text,phonemes=ph,speed=speed,voice=voice,d=d,samples=y.size))
    (HERE/"fresh.json").write_text(json.dumps(result,indent=2,ensure_ascii=False),encoding="utf-8");print(result)
if __name__=="__main__":main()
