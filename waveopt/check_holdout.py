"""Check the fused 65-frame DLA's uncropped, unnormalized PCM against Android FP32."""
import argparse
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('result', type=Path)
    folder = p.parse_args().result
    corpus = json.loads((ROOT/'quant/generator/corpus/manifest.json').read_text(encoding='utf-8'))
    runs = [json.loads(line) for line in (folder/'phone.jsonl').read_text(encoding='utf-8-sig').splitlines() if line.startswith('{')]
    rows = {}
    for j, case in enumerate(c for c in corpus if c['split']=='test'):
        key = case['id']
        ref = np.fromfile(ROOT/'quant/generator/phone/cpu'/f'{key}.f32','<f4').astype(float)
        y = np.fromfile(folder/f'{key}.f32','<f4').astype(float)
        run, = (r for r in runs if r.get('job')==j)
        if run['npu_runs']!=1 or run['output_bytes']!=156000 or len(ref)!=len(y) or len(y)!=case['d']*600:
            raise ValueError(f'{key}: wrong route, ABI or duration')
        snr = float(20*np.log10(np.linalg.norm(ref)/np.linalg.norm(y-ref)))
        if not np.isfinite(y).all() or not snr>=35:
            raise ValueError(f'{key}: waveform SNR {snr}')
        rows[key] = dict(voice=case['voice'],samples=len(y),snr_db=snr)
    (folder/'heldout.json').write_text(json.dumps(rows,indent=2)+'\n')
    print(rows)

if __name__=='__main__': main()
