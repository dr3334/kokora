"""Isolated Android CPU-EP A/B/C. Never replaces a deployed model."""
import argparse,json,shlex,subprocess
import numpy as np
from data import HERE,ROOT,FP
from run import scores

OUT=HERE/'android'
MODES=['fp32','official_q8','gen_linear']


def adb(*args):
    return subprocess.run(['adb',*args],capture_output=True,text=True,check=True,
                          encoding='utf8',errors='replace').stdout


def prepare():
    deployed=json.loads((ROOT/'hybrid/build/deployment.json').read_text())
    if adb('get-serialno').strip()!=deployed['serial']: raise RuntimeError('Unexpected device')
    r=adb('shell','mktemp -d /data/local/tmp/kokora-quant.XXXXXX').strip()
    base=deployed['remote'];OUT.mkdir(exist_ok=True)
    cfg=dict(remote=r,serial=deployed['serial'],runtime=base,affinity='f0',threads=4)
    (OUT/'deployment.json').write_text(json.dumps(cfg,indent=2))
    adb('push',str(ROOT/'hybrid/build/fixture'),r+'/fixture')
    for mode in MODES:
        adb('shell',f'mkdir {shlex.quote(r+"/"+mode)}')
        adb('push',str(FP if mode=='fp32' else HERE/(mode+'.onnx')),r+'/'+mode+'/cpu.onnx')
    print(r,flush=True)


def bench():
    cfg=json.loads((OUT/'deployment.json').read_text())
    if adb('get-serialno').strip()!=cfg['serial']: raise RuntimeError('Unexpected device')
    r,b=cfg['remote'],cfg['runtime']
    ts={m:[] for m in MODES}; status={};temps=[]
    for ix,m in enumerate(MODES+MODES[::-1]):
        if m in status: continue
        temps.append([ix,m,adb('shell','dumpsys battery | grep temperature').strip()])
        args=[b+'/kokora','cpu',r+'/fixture','out.f32','5','2','4']
        cmd='cd '+shlex.quote(r+'/'+m)+' && LD_LIBRARY_PATH='+shlex.quote(b)+' taskset f0 '+shlex.join(args)
        p=subprocess.run(['adb','shell',cmd],capture_output=True,text=True,encoding='utf8',errors='replace')
        (OUT/f'{ix}-{m}.log').write_text(p.stdout+p.stderr,encoding='utf8')
        rows=[json.loads(s) for s in p.stdout.splitlines() if s.startswith('{')]
        times=[x for x in rows if x.get('iteration',-1)>=0]
        if not times or p.returncode: status[m]=dict(returncode=p.returncode,log=f'{ix}-{m}.log');continue
        assert len(times)==5 and all(x['npu_runs']==0 for x in times)
        ts[m].extend(x['ms'] for x in times)
        adb('pull',r+'/'+m+'/out.f32',str(OUT/(m+'.f32')))
        print(m,ts[m][-5:],flush=True)
    ref=np.fromfile(OUT/'fp32.f32','<f4')
    for m,vs in ts.items():
        if not vs:continue
        y=np.fromfile(OUT/(m+'.f32'),'<f4')
        if not np.isfinite(y).all(): raise ValueError(f'Non-finite {m} waveform')
        status[m]=dict(samples=y.size,n=len(vs),p50_ms=float(np.median(vs)),p95_ms=float(np.percentile(vs,95)))
        if m!='fp32':
            status[m].update(scores(ref,y))
    report=dict(ort='1.24.3',cases=['test_hello'],cpu_affinity='f0',threads=4,measured=status,temperatures=temps)
    (OUT/'summary.json').write_text(json.dumps(report,indent=2))
    print(report)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('command',choices=['prepare','bench'])
    args=p.parse_args();{'prepare':prepare,'bench':bench}[args.command]()
