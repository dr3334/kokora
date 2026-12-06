from pathlib import Path
import argparse, json
import numpy as np
import onnxruntime as ort
import sys

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
CACHE=ROOT/'experiments/zipformer-titan1-npu/cache'
sys.path.insert(0,str(CACHE))
from capture import features,read_pcm16

def sessions():
    base=ROOT/'models/zipformer-small-bilingual-zh-en-2023-02-16'
    opts=ort.SessionOptions();opts.intra_op_num_threads=1
    return [ort.InferenceSession(str(base/(n+'-epoch-99-avg-1.onnx')),opts,
        providers=['CPUExecutionProvider']) for n in ('decoder','joiner')]

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--batch',action='store_true');arg=ap.parse_args()
    fixture=ROOT/'experiments/zipformer-titan1-cpu/fixtures'
    refs={}
    for row in (fixture/'refs.tsv').read_text(encoding='utf-8').splitlines():
        name,_,text=row.split('\t')
        refs[name]=text
    code=ROOT/'models/zipformer-small-bilingual-zh-en-2023-02-16'
    dec,joi=sessions()
    tokens=np.asarray([[-1,0],[0,3],[2,472],[456,6253]],dtype=np.int64)
    vec_fp32=dec.run(None,{'y':tokens})[0]
    rng=np.random.default_rng(3)
    x=rng.normal(0,0.8,[4,512]).astype(np.float32)
    logits=joi.run(None,{'encoder_out':x,'decoder_out':vec_fp32})[0]
    f={n:features(read_pcm16(fixture/n),39,32)[1] for n in refs} if arg.batch else {}
    f['official-mixed.wav']=features(read_pcm16(code/'test_wavs/0.wav'),39,32)[1]
    np.savez(HERE/'build/host-asr.npz',**f,probe_tokens=tokens,probe_encoder=x,expected_decoder=vec_fp32,
             expected_logits=logits)
    print('Host fixtures:',len(f),'wavs',sum(len(v) for v in f.values()),'chunks')
if __name__=='__main__':main()
