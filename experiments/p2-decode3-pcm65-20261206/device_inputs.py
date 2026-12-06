"""Prepare Titan 1 smart inputs: independent held-out voices and neighboring 32/65 boundaries."""
from pathlib import Path
import json,sys
import numpy as np
import onnx
import onnxruntime as ort
from build_decoder import ROOT,MODEL

HERE=Path(__file__).parent
CORPUS=ROOT/'quant/generator'
sys.path.insert(0,str(ROOT/'hybrid'))
from synthesize import make_inputs

def main():
    m=onnx.load(MODEL)
    dur="/encoder/Gather_output_0"
    model=onnx.utils.Extractor(m).extract_model(['input_ids','style','speed'],[dur])
    opts=ort.SessionOptions()
    opts.intra_op_num_threads=4
    pred=ort.InferenceSession(model.SerializeToString(),opts,providers=['CPUExecutionProvider'])
    del m,model
    vocab=json.loads((ROOT/'models/kokoro-v1.0/tokenizer.json').read_text())['model']['vocab']
    voice_heart=ROOT/'models/kokoro-v1.0/voices/af_heart.bin'
    heart=np.fromfile(voice_heart,'<f4').reshape(-1,1,256)
    refs=[]
    for ph,d_targets in [('hˈaɪ.',(32,33)),('həlˈoʊ wˈɜɹld.',(65,66))]:
        missing=set(d_targets)
        ids=np.array([[0,*[vocab[s] for s in ph],0]],np.int64)
        for v in sorted(np.arange(.35,2.1,.003),key=lambda x:abs(1-x)):
            if not missing: break
            speed=np.array([v],np.float32)
            d=int(pred.run(None,{'input_ids':ids,'style':heart[len(ph)],'speed':speed})[0].sum())
            if d in missing:
                missing.remove(d)
                label=f'd{d}'
                refs.append(dict(id=label,voice='af_heart',d=d,speed=speed.item(),phonemes=ph))
                make_inputs(ph,voice_heart,speed.item(),HERE/'smart_inputs'/label,smart=True)
        if missing: print(f'{ph}: unobserved durations {missing}')
    for case in json.loads((CORPUS/'corpus/manifest.json').read_text(encoding='utf-8')):
        if case['split']=='test':
            refs.append(case)
            voice=voice_heart if case['voice']=='af_heart' else CORPUS/'voices'/(case['voice']+'.bin')
            make_inputs(case['phonemes'],voice,case['speed'],HERE/'smart_inputs'/case['id'],smart=True)
    (HERE/'smart_inputs/manifest.json').write_text(json.dumps(refs,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print([(p['id'],p['d'],p['speed']) for p in refs])

if __name__=='__main__':
    main()

