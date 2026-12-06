"""Exercise the published smart CLI on the attached board and verify exported PCM."""
import argparse
import json
import subprocess
import sys
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--install',action='store_true')
    a=p.parse_args()
    e=ROOT/'segmentation/evidence';e.mkdir(exist_ok=True)
    ph=json.loads((ROOT/'vocoder/bucket200-fold-fp16io/long/fixture.json').read_text(encoding='utf-8'))['phonemes']
    base=[sys.executable,'-X','utf8',str(ROOT/'hybrid/synthesize.py')]
    def synth(log,args):
        run=subprocess.run(base+list(map(str,args)),cwd=ROOT,stdout=subprocess.PIPE,encoding='utf-8',check=True)
        (e/log).write_text(run.stdout,encoding='utf-8');print(run.stdout,flush=True)
    synth('device.log',(['--install'] if a.install else [])+
          ['--phonemes','həlˈoʊ wˈɜɹld.','--phonemes',ph+' '+ph,'--output',e/'demo','--segments-dir',e/'parts'])
    for d in (200,201):
        speed,=np.fromfile(ROOT/f'hybrid/build/edge{d}/speed.bin','<f4')
        synth(f'edge{d}.log',['--phonemes',ph,'--speed',str(float(speed)),'--output',e/f'edge{d}.wav',
                              '--segments-dir',e/f'edge{d}'])
    synth('over510.log',['--phonemes',' '.join([ph]*12),'--speed','1.35','--output',e/'over510.wav','--segments-dir',e/'over510'])
    subprocess.run([sys.executable,str(ROOT/'segmentation/verify.py')],cwd=ROOT,check=True)

if __name__=='__main__':main()
