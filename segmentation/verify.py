"""Verify saved smart CLI manifests and exact PCM composition, including held timing boundaries."""
import argparse,json,wave
from pathlib import Path
import numpy as np
def audio(p):
    with wave.open(str(p),'rb') as w:
        assert (w.getframerate(),w.getnchannels(),w.getsampwidth())==(24000,1,2)
        return np.frombuffer(w.readframes(w.getnframes()),'<i2')
def check(segments,wav,text):
    m=json.loads((segments/'segments.json').read_text(encoding='utf-8'))
    acc=[];offset=0
    for part in m['segments']:
        assert part['begin']==offset and text[part['begin']:part['end']]==part['phonemes']
        w=audio(segments/part['file'])
        d=part['frames']; assert 1<=d<=200 and len(w)==600*d
        assert part['head_trim']==part['tail_trim']==0, "Smart must preserve every segment sample"
        assert part['end']>offset
        acc.append(w);offset=part['end']
    assert offset==len(text) and m['npu_runs']==len(acc)
    joined=audio(wav)
    assert m['samples']==sum(len(w) for w in acc)==len(joined)
    assert np.array_equal(np.concatenate(acc),joined), "Joint PCM differs from complete parts"
    return dict(symbols=offset,segments=len(acc),frames=[p['frames'] for p in m['segments']],
                duration_only_runs=m['duration_only_runs'],npu_runs=m['npu_runs'],samples=m['samples'])
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1])
    root=p.parse_args().root;e=root/'segmentation/evidence'
    ph=json.loads((root/'vocoder/bucket200-fold-fp16io/long/fixture.json').read_text(encoding='utf-8'))['phonemes']
    examples=[('short',e/'parts/utterance-001',e/'demo/001.wav','həlˈoʊ wˈɜɹld.'),
              ('long',e/'parts/utterance-002',e/'demo/002.wav',ph+' '+ph),
              *[(f'edge{d}',e/f'edge{d}/utterance-001',e/f'edge{d}.wav',ph) for d in (200,201)],
              ('over510',e/'over510/utterance-001',e/'over510.wav',' '.join([ph]*12))]
    summary={n:check(s,w,t) for n,s,w,t in examples}
    assert summary['edge200']['frames']==[200]
    assert summary['edge201']['duration_only_runs']>=1 and summary['edge201']['segments']>=2
    (e/'checks.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(summary)
