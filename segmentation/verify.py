"""Verify saved smart CLI manifests and exact PCM composition, including held timing boundaries."""
import argparse,json,sys,wave
from pathlib import Path
import numpy as np
if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from segmentation.manifest import validate


def audio(p):
    with wave.open(str(p),'rb') as w:
        if (w.getframerate(),w.getnchannels(),w.getsampwidth())!=(24000,1,2):
            raise ValueError(f"Expected mono 24 kHz PCM16: {p}")
        return np.frombuffer(w.readframes(w.getnframes()),'<i2')
def check(segments,wav,text,*,published=False):
    m=json.loads((segments/'segments.json').read_text(encoding='utf-8'))
    try:
        validate(m, text, require_ports=published)
    except ValueError as exc:
        raise AssertionError(str(exc)) from exc
    acc=[]
    for part in m['segments']:
        w=audio(segments/part['file'])
        d=part['frames']
        if len(w)!=600*d:
            raise AssertionError(f"Wrong duration for {part['file']}")
        acc.append(w)
    joined=audio(wav)
    if not m['samples']==sum(len(w) for w in acc)==len(joined):
        raise AssertionError("Incorrect total sample count")
    if not np.array_equal(np.concatenate(acc),joined):
        raise AssertionError("Joint PCM differs from complete parts")
    return dict(symbols=len(text),segments=len(acc),frames=[p['frames'] for p in m['segments']],
                duration_only_runs=m['duration_only_runs'],npu_runs=m['npu_runs'],samples=m['samples'])


def examples(root):
    e=root/'segmentation/evidence'
    ph=json.loads((root/'vocoder/bucket200-fold-fp16io/long/fixture.json').read_text(encoding='utf-8'))['phonemes']
    return [('short',e/'parts/utterance-001',e/'demo/001.wav','həlˈoʊ wˈɜɹld.'),
              ('long',e/'parts/utterance-002',e/'demo/002.wav',ph+' '+ph),
              *[(f'edge{d}',e/f'edge{d}/utterance-001',e/f'edge{d}.wav',ph) for d in (200,201)],
              ('over510',e/'over510/utterance-001',e/'over510.wav',' '.join([ph]*12))]


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1])
    root=p.parse_args().root;e=root/'segmentation/evidence'
    summary={n:check(s,w,t,published=True) for n,s,w,t in examples(root)}
    if summary['edge200']['frames']!=[200] or not summary['edge201']['duration_only_runs'] or summary['edge201']['segments']<2:
        raise ValueError("Unexpected 200/201-frame routing")
    (e/'checks.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(summary)
