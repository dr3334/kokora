from pathlib import Path
import json
import MNN.expr as expr,MNN.nn as nn
import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
spec=json.loads((HERE/'build/ports.json').read_text())['encoder']
ins=[x['name'] for x in spec['input']]
outs=[x['name'] for x in spec['output']]
fixture=ROOT/'experiments/zipformer-titan1-npu/cache/encoder-fp32.npz'
def vals(f,group):
    return {n:f[group+n] for n in (ins if group=='in__' else outs)}
with np.load(fixture,allow_pickle=False) as f:
    samples=vals(f,'in__'); refs=vals(f,'out__')
print('loading',flush=True)
enc=nn.load_module_from_file(str(HERE/'package/model/encoder.mnn'),ins,outs,thread_num=1)
state=None
rows=[]
for chunk in range(len(samples['x'])):
    current={name:(values[chunk] if state is None or name=='x' else state['new_'+name]) for name,values in samples.items()}
    iv=[]
    for name in ins:
        a=current[name]
        iv.append(expr.const(a.astype(np.int32,copy=False).ravel().tolist() if a.dtype.kind=='i' else a.ravel().tolist(),
                             list(a.shape),expr.NCHW,expr.int if a.dtype.kind=='i' else expr.float))
    ov=enc.onForward(iv)
    state={}
    if len(ov)!=len(outs):raise ValueError('unexpected MNN output count')
    for name,var in zip(outs,ov):
        ref=refs[name][chunk]
        a=np.array(var.read(),copy=True).reshape(ref.shape)
        if not np.isfinite(a).all():raise ValueError(f'{chunk} {name}: non-finite output')
        if ref.dtype.kind=='i' and not np.array_equal(a,ref):raise ValueError(f'{chunk} {name}: counter drift')
        if var.shape != list(ref.shape):raise ValueError(f'{chunk} {name}: shape mismatch {var.shape} vs {ref.shape}')
        state[name]=a
    want=refs['encoder_out'][chunk];got=state['encoder_out']
    error={'relative_l2':float(np.linalg.norm(got-want)/np.linalg.norm(want)),
           'max_abs':float(np.max(np.abs(got-want)))}
    maxi=max(float(np.linalg.norm(state[k]-r[chunk])/max(np.linalg.norm(r[chunk]),1e-9)) for k,r in refs.items())
    rows.append({'chunk':chunk,'encoder_out':error,'all_state_max_relative_l2':maxi})
    print(chunk,error,maxi,flush=True)
out={'chunks':len(rows),'first':rows[0],'max_relative_l2':max(r['encoder_out']['relative_l2'] for r in rows),
     'all_state_max_relative_l2':max(r['all_state_max_relative_l2'] for r in rows),'samples':rows}
(HERE/'logs/host-encoder.json').write_text(json.dumps(out,indent=2)+'\n')
assert out['max_relative_l2']<1e-4,out
