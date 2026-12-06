"""ABBA: identical smart segmentation and NEON STFT, spectral return vs fused PCM return."""
import argparse,json,subprocess,shlex
from pathlib import Path
import numpy as np

def main():
 p=argparse.ArgumentParser();p.add_argument('spectral');p.add_argument('pcm');p.add_argument('--label',default='pcm');p.add_argument('--dest',type=Path,default=Path('waveopt/abba'));a=p.parse_args()
 d=a.dest;d.mkdir(exist_ok=True,parents=True)
 labels=['d26','d65','d92','d146']
 manifest=''.join(f'{a.pcm}/inputs/{k}\t{a.pcm}/bench-{k}.f32\n' for k in labels)
 (d/'jobs.tsv').write_bytes(manifest.encode());subprocess.run(['adb','push',str(d/'jobs.tsv'),a.pcm+'/jobs.tsv'],check=True)
 data={};refs={'d26':'final26-abba','d65':'final65-abba','d92':'final92-abba','d146':'auto146-abba'}
 for i,(mode,remote) in enumerate([('spectral',a.spectral),(a.label,a.pcm),(a.label,a.pcm),('spectral',a.spectral)]):
    cmd=f'cd {shlex.quote(remote)} && LD_LIBRARY_PATH=. KOKORA_VOICE={shlex.quote(a.pcm+"/voice.bin")} taskset f0 ./kokora smart @{shlex.quote(a.pcm+"/jobs.tsv")} - 3 2 4'
    log=subprocess.check_output(['adb','shell',cmd],encoding='utf-8');(d/f'{i}-{mode}.jsonl').write_text(log)
    rows=[json.loads(s) for s in log.splitlines() if s.startswith('{')]
    for j,k in enumerate(labels):
        r=[v for v in rows if v.get('job')==j and v['iteration']>=0]
        if len(r)!=3 or any(v['npu_runs']!=1 or v['duration_only_runs'] for v in r):raise ValueError(r)
        rec=data.setdefault(k,{}).setdefault(mode,{'raw_ms':[]});rec['raw_ms'] += [v['ms'] for v in r]
        rec['io_bytes']=r[0]['input_bytes']+r[0]['output_bytes']
        if i>=2:
            f=d/f'{mode}-{k}.f32';subprocess.run(['adb','pull',a.pcm+'/bench-'+k+'.f32',str(f)],check=True,capture_output=True)
            y=np.fromfile(f,'<f4').astype(float);ref=np.fromfile(Path('experiments')/refs[k]/'cpu.f32','<f4').astype(float)
            rec['snr_db']=float(-20*np.log10(np.linalg.norm(y-ref)/np.linalg.norm(ref)))
    print(i,mode,[round(np.median(data[k][mode]['raw_ms'])) for k in labels],flush=True)
 for k,modes in data.items():
    for mode,v in modes.items():
        v.update(p50_ms=float(np.median(v['raw_ms'])),p95_ms=float(np.percentile(v['raw_ms'],95)))
 (d/'summary.json').write_text(json.dumps(data,indent=2)+'\n')
if __name__=='__main__':main()
