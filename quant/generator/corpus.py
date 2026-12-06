"""Collect genuine generator boundaries from disjoint utterance/voice tuples."""
import json,sys
from pathlib import Path
import numpy as np
import onnx
import onnxruntime as ort

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT/"vocoder"))
from bucket import pack

CASES={
"train":[("Good morning.","ɡʊd mˈɔɹnɪŋ.",1.15,"af_heart"),
         ("Thank you.","θˈæŋk jˈu.",1.3,"af_bella"),
         ("Come here.","kˈʌm hˈɪɹ.",1.0,"am_michael"),
         ("See you.","sˈi jˈu.",1.45,"af_heart"),
         ("Open it.","ˈoʊpən ɪt.",1.3,"am_michael"),
         ("Please wait.","plˈiz wˈeɪt.",1.1,"af_bella"),
         ("Quiet now.","kwˈaɪət nˈaʊ.",1.55,"af_heart"),
         ("Yes!","jˈɛs!",1.65,"am_michael")],
"dev":[("Try again.","tɹˈaɪ əɡˈɛn.",1.35,"af_bella"),
       ("Good night.","ɡʊd nˈaɪt.",1.0,"am_michael"),
       ("Very nice.","vˈɛɹi nˈaɪs.",1.4,"af_heart")],
"test":[("Hello world.","həlˈoʊ wˈɜɹld.",1.0,"af_heart"),
        ("Blue sky.","blˈu skˈaɪ.",1.3,"am_adam"),
        ("It's ready.","ɪts ɹˈɛdi.",1.15,"af_bella"),
        ("Hi.","hˈaɪ.",1.7,"am_michael")]}

def main():
    out=HERE/"corpus";out.mkdir(exist_ok=True)
    m=onnx.load(ROOT/"models/kokoro-v1.0/onnx/model.onnx")
    base=json.loads((ROOT/"vocoder/bucket-fold/reference.json").read_text())
    names=base["inputs"]+[base["output"]]
    vi={v.name:v for v in m.graph.value_info}
    for k in names:m.graph.output.append(vi[k])
    opts=ort.SessionOptions();opts.intra_op_num_threads=4
    sess=ort.InferenceSession(m.SerializeToString(),sess_options=opts,providers=["CPUExecutionProvider"])
    vocab=json.loads((ROOT/"models/kokoro-v1.0/tokenizer.json").read_text())["model"]["vocab"]
    manifest=[]
    for split,cases in CASES.items():
        for idx,(text,ph,speed,voice) in enumerate(cases):
            voicepath=(ROOT/"models/kokoro-v1.0/voices" if voice=="af_heart" else HERE/"voices")/(voice+".bin")
            style=np.fromfile(voicepath,"<f4").reshape(-1,1,256)[len(ph)]
            data=dict(input_ids=np.array([[0,*[vocab[c] for c in ph],0]],np.int64),style=style,speed=np.array([speed],np.float32))
            a,s,styleh,y,w=sess.run(names+["waveform"],data);d=a.shape[2]//2
            if not 1<=d<=65:raise ValueError((text,d))
            case=f"{split}{idx}"
            dest=out/case;dest.mkdir(exist_ok=True)
            for k,v in data.items():v.tofile(dest/(k+".bin"))
            for i,t in enumerate(pack(a,s,styleh)):t.tofile(dest/f"in{i}.f32")
            np.savez(dest/"ref.npz",segment=y,wave=w)
            manifest.append(dict(id=case,split=split,text=text,phonemes=ph,voice=voice,speed=speed,d=d))
            print(case,text,voice,d,flush=True)
    (out/"manifest.json").write_text(json.dumps(manifest,indent=2,ensure_ascii=False),encoding="utf-8")
if __name__=="__main__":main()
