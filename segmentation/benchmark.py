"""Compare the installed smart policy with the original Android CPU model, incl. a split phrase."""
import argparse,json,re,shlex,subprocess,sys,tempfile
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'hybrid'))
from synthesize import MODEL,make_inputs
sys.path.insert(0, str(ROOT))
from segmentation.manifest import validate


def check_device(device, serial):
    if not serial or device("get-serialno") != serial:
        raise ValueError("Connect the Android device used for smart deployment")
    if device("shell","getprop ro.board.platform").lower() != "mt6897":
        raise ValueError("This benchmark requires the MT6897 deployment")
    if device("shell","getprop ro.kernel.qemu") == "1":
        raise ValueError("Emulator timings are not accepted")


def hot_times(rows, job, mode, label, text):
    runs = [row for row in rows if row.get("job")==job and row["iteration"]>=0]
    if sorted(r["iteration"] for r in runs) != [0,1,2]:
        raise ValueError(f"{label}: incomplete or duplicate hot iterations")
    times = []
    for rec in runs:
        expected = 0 if mode=="cpu" else (2 if label=="split" else 1)
        if rec["npu_runs"] != expected or not np.isfinite(rec["ms"]) or rec["ms"]<=0:
            raise ValueError(f"{label}: invalid route or timing")
        if mode=="smart":
            # Raw CLI output has offsets only; synthesize.py adds the phonemes on export.
            parts = [dict(s, phonemes=text[s["begin"]:s["end"]]) for s in rec["segments"]]
            validate(dict(rec, segments=parts), text)
        times.append(rec["ms"])
    return times

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--dest',type=Path,required=True)
    a=p.parse_args();dest=a.dest.resolve();dest.mkdir(parents=True,exist_ok=True)
    cfg=json.loads((ROOT/'hybrid/build/deployment-smart.json').read_text())
    adb=['adb','-s',cfg['serial']]
    def device(*args):return subprocess.check_output([*adb,*map(str,args)],encoding='utf-8').strip()
    live=cfg['remote']
    if not re.fullmatch(r'/data/local/tmp/kokora\.demo\.[A-Za-z0-9]+',live) or cfg['mode']!='smart':raise ValueError(cfg)
    check_device(device, cfg['serial'])
    r=device('shell','mktemp -d /data/local/tmp/kokora.measure.XXXXXX')
    if not re.fullmatch(r'/data/local/tmp/kokora\.measure\.[A-Za-z0-9]+',r):raise ValueError(r)
    (dest/'remote.txt').write_text(r+'\n')
    voice=MODEL/'voices/af_heart.bin'
    ph=json.loads((ROOT/'vocoder/bucket200-fold-fp16io/long/fixture.json').read_text(encoding='utf-8'))['phonemes']
    vocab=json.loads((MODEL/'tokenizer.json').read_text())['model']['vocab']
    dec={n:k for k,n in vocab.items()};cases={}
    for label in ['d26','d65','d92','d146']:
        source=ROOT/'waveopt/inputs'/label
        cases[label]=(''.join(dec[i] for i in np.fromfile(source/'input_ids.bin','<i8')),np.fromfile(source/'speed.bin','<f4').item())
    cases['split']=(ph+' '+ph,1.)
    with tempfile.TemporaryDirectory() as tmp:
        t=Path(tmp)
        for mode in ['cpu','smart']:
            lines=[]
            for label,(s,speed) in cases.items():
                make_inputs(s,voice,speed,t/mode/label,smart=mode=='smart')
                lines.append(f'{r}/{mode}/{label}\t{r}/{mode}-{label}.f32\n')
            (t/(mode+'.tsv')).write_bytes(''.join(lines).encode())
            device('push',t/mode,t/(mode+'.tsv'),r+'/')
        device('push',MODEL/'onnx/model.onnx',r+'/cpu.onnx');device('push',voice,r+'/voice.bin')
    ts={k:{'cpu':[],'smart':[]} for k in cases};result={k:{} for k in cases}
    for idx,mode in enumerate(['cpu','smart','smart','cpu']):
        cwd=live if mode=='smart' else r
        line=f'cd {cwd} && LD_LIBRARY_PATH={live} KOKORA_VOICE={r}/voice.bin taskset f0 {live}/kokora {mode} @{r}/{mode}.tsv - 3 2 4'
        log=device('shell',line);(dest/f'{idx}-{mode}.jsonl').write_text(log+'\n')
        rows=[json.loads(s) for s in log.splitlines() if s.startswith('{')]
        for j,k in enumerate(cases):
            ts[k][mode].extend(hot_times(rows,j,mode,k,cases[k][0]))
            if idx>=2:
                device('pull',r+f'/{mode}-{k}.f32',dest/f'{mode}-{k}.f32')
        print(idx,mode,flush=True)
    for k in cases:
        waves={}
        for mode,raw in ts[k].items():
            y=waves[mode]=np.fromfile(dest/f'{mode}-{k}.f32','<f4').astype(float)
            if not len(y) or not np.isfinite(y).all():raise ValueError(k)
            med=np.median(raw)
            result[k][mode]=dict(samples=len(y),n=len(raw),p50_ms=med,p95_ms=np.percentile(raw,95),rtf=med*24/len(y))
        ref,y=waves['cpu'],waves['smart']
        result[k]['speedup']=result[k]['cpu']['p50_ms']/result[k]['smart']['p50_ms']
        if k!='split':
            if y.shape!=ref.shape:raise ValueError(k)
            result[k]['snr_db']=float(20*np.log10(np.linalg.norm(ref)/np.linalg.norm(y-ref)))
    (dest/'summary.json').write_text(json.dumps(result,indent=2)+'\n')
    # Release the temporary copy of the 300+ MB model; saved results remain on the host.
    device('shell',shlex.join(['rm','-f',r+'/cpu.onnx']))

if __name__=='__main__':main()
