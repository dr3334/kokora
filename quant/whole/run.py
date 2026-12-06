"""Run unchanged waveform model, profile actual kernel I/O types, probe token durations."""
import argparse, collections, gc, json, time, wave
import numpy as np
import onnx
import onnxruntime as ort
from data import *


def options():
    o=ort.SessionOptions();o.intra_op_num_threads=3;o.inter_op_num_threads=1;o.log_severity_level=3
    return o


def kernel_inventory(events):
    signatures=collections.Counter()
    for e in events:
        a=e.get('args',{})
        if e.get('cat')!='Node' or not e['name'].endswith('_kernel_time') or not a.get('input_type_shape'): continue
        types=lambda ios: tuple(next(iter(i),'?') for i in a.get(ios,[]))
        signatures[(a['op_name'], types('input_type_shape'), types('output_type_shape'))]+=1
    return [dict(op=k[0],inputs=k[1],outputs=k[2],count=v) for k,v in signatures.most_common()]


def mel(y):
    # 40 mel filters; 25-ms Hann windows, 10-ms hop, no utterance gain normalization.
    f=np.linspace(0,12000,513); hz=lambda m:700*(10**(m/2595)-1)
    edges=hz(np.linspace(2595*np.log10(1+40/700),2595*np.log10(1+10000/700),42))
    bank=np.array([np.maximum(0,np.minimum((f-a)/(b-a),(c-f)/(c-b))) for a,b,c in zip(edges,edges[1:],edges[2:])])
    frames=np.lib.stride_tricks.sliding_window_view(y,600)[::240]
    return 10*np.log10(np.maximum((abs(np.fft.rfft(frames*np.hanning(600),1024))**2)@bank.T,1e-8))


def scores(ref,y):
    a,b=mel(ref),mel(y)
    # Use the FP reference floor for both. Report global normalized-time comparison;
    # per-token timing shifts and acoustics can both contribute.
    floor=a.max()-65
    b=np.stack([np.interp(np.linspace(0,len(b)-1,len(a)),np.arange(len(b)),v) for v in b.T],axis=1)
    v={'delta_samples':len(y)-len(ref),
       'rel_duration':len(y)/len(ref)-1,'rms_ratio':float(np.linalg.norm(y)/np.sqrt(y.size)*np.sqrt(ref.size)/np.linalg.norm(ref)),
       'mel_db_mae_scaled_time': float(np.abs(np.maximum(a,floor)-np.maximum(b,floor)).mean())}
    if y.shape==ref.shape:
        d=(y-ref).astype('float64');r=ref.astype('float64')
        v['wave_snr_db']=float(20*np.log10(np.linalg.norm(r)/max(np.linalg.norm(d),1e-12)))
    return v


def run(mode,keys):
    path=FP if mode=='fp32' else HERE/(mode+'.onnx')
    out=HERE/'results'/mode;out.mkdir(parents=True,exist_ok=True)
    opts=options();opts.enable_profiling=True;opts.profile_file_prefix=str(out/'trace')
    sess=ort.InferenceSession(str(path),opts,providers=['CPUExecutionProvider'])
    # Profile exactly ONE execution for a concrete graph/dtype inventory, not inference timing.
    sess.run(None,feed(keys[0])); trace=Path(sess.end_profiling())
    (out/'kernels.json').write_text(json.dumps(kernel_inventory(json.loads(trace.read_text())),indent=2))
    trace.unlink()
    meta={}
    for k in keys:
        t=time.perf_counter()
        y,=sess.run(['waveform'],feed(k));y=y.reshape(-1)
        assert np.isfinite(y).all() and y.size and np.linalg.norm(y)>0
        ms=(time.perf_counter()-t)*1000
        np.save(out/(k+'.npy'),y)
        with wave.open(str(out/(k+'.wav')),'wb') as w:
            w.setparams((1,2,24000,0,'NONE','not compressed'))
            w.writeframes(np.rint(np.clip(y,-1,1)*32767).astype('<i2').tobytes())
        v=dict(samples=y.size,rms=float(np.sqrt(np.mean(y*y))),ms_single=ms)
        if mode!='fp32':
            v.update(scores(np.load(HERE/'results/fp32'/(k+'.npy')),y))
        meta[k]=v;print(k,v,flush=True)
    del sess;gc.collect()
    # Keep only duration ancestors; timing measured above excludes this probe.
    src=onnx.load(path); need={DUR}; keep=[]
    for n in reversed(src.graph.node):
        if need.intersection(n.output):keep.append(n);need.update(n.input)
    dur=next(v for v in src.graph.value_info if v.name==DUR)
    g=onnx.helper.make_graph(keep[::-1],'duration',[v for v in src.graph.input if v.name in need],
            [dur],[v for v in src.graph.initializer if v.name in need])
    model=onnx.helper.make_model(g,opset_imports=src.opset_import);model.ir_version=src.ir_version
    del src, g, keep; gc.collect()
    ss=ort.InferenceSession(model.SerializeToString(),options(),providers=['CPUExecutionProvider'])
    for k in keys:
        x=feed(k); d=ss.run(None,{v.name:x[v.name] for v in ss.get_inputs()})[0].ravel()
        meta[k]['durations']=d.tolist()
        if mode!='fp32':
            ref=json.loads((HERE/'results/fp32/metrics.json').read_text())[k]['durations']
            meta[k]['changed_durations']=int(np.count_nonzero(np.array(ref)!=d))
    existing=json.loads((out/'metrics.json').read_text()) if (out/'metrics.json').exists() else {}
    existing.update(meta)
    (out/'metrics.json').write_text(json.dumps(existing,indent=2))


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('model');ap.add_argument('keys',nargs='*');a=ap.parse_args()
    run(a.model,a.keys or [k for k in CASES if not k.startswith('cal_')])
