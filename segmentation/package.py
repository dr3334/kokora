"""Assemble the smart graph from a bucket graph without changing its CPU-only fallback API."""
import argparse,sys
from pathlib import Path
import onnx
from gate import duration_gate
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'cpuopt'))
from rewrite import rewrite_parallel_stft
sys.path.insert(0,str(ROOT/'hybrid'))
from guard_vocoder import guard
from package_config import ARCHIVES,HALF_PORTS,SMART_PCM
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--base',type=Path,help='Override the measured per-capacity policy with a prebuilt bucket graph')
    p.add_argument('--dest',type=Path,default=ROOT/'hybrid/build/smart.onnx')
    p.add_argument('--stock-stft',action='store_true',help='Use the original ORT STFT for A/B')
    p.add_argument('--gather-alignment',action='store_true',help='Use a shared frame-to-token index instead of dense alignment')
    p.add_argument('--packed-io',action='store_true',help='Pack dynamic inputs directly into reusable static DLA buffers (candidate CLI required)')
    a=p.parse_args()
    if a.base and a.packed_io: p.error('--packed-io cannot change a prebuilt --base')
    if a.base:
        m=onnx.load(a.base)
    else:
        m=guard(onnx.load(ROOT/'models/kokoro-v1.0/onnx/model.onnx'),ROOT/'vocoder/bucket-fold',
                bind_style=False,bucket_min=1,capacities=list(ARCHIVES),named=True,half_caps=HALF_PORTS,pcm_caps=SMART_PCM,packed=a.packed_io)
    if not a.stock_stft:rewrite_parallel_stft(m)
    if a.gather_alignment:
        from alignment import rewrite_gather_alignment
        rewrite_gather_alignment(m)
    onnx.save(duration_gate(m),a.dest)
