from pathlib import Path
import json,re
import numpy as np
import MNN.nn as nn
import MNN.expr as expr

HERE=Path(__file__).resolve().parent
BASE=HERE.parents[1]/'zipformer-titan1-cpu'
ONNX=HERE.parents[2]/'models/zipformer-small-bilingual-zh-en-2023-02-16'
PORTS=json.loads((HERE/'build/ports.json').read_text())
MODEL=HERE/'package/model'
def get_names(side,part):return [p['name'] for p in PORTS[part][side]]
def module(part):
    return nn.load_module_from_file(str(MODEL/(part+'.mnn')),get_names('input',part),get_names('output',part),thread_num=1)
def run(model,inputs,ports):
    iv=[expr.const(a.ravel().tolist(),list(a.shape),expr.NCHW,expr.int if a.dtype.kind=='i' else expr.float) for a in inputs]
    ov=model.onForward(iv)
    out=[]
    for v,p in zip(ov,ports,strict=True):
        got=np.array(v.read(),copy=True)
        if got.shape!=tuple(p['shape']) or not np.isfinite(got).all():raise ValueError(f'Invalid MNN output {p["name"]}, {got.shape}')
        out.append(got)
    return out
def generic(part,m,*args):return run(m,args,PORTS[part]['output'])
def first(part,m,*args):return generic(part,m,*args)[0]

def main():
    f=np.load(HERE/'build/host-asr.npz',allow_pickle=False)
    enc,dec,joi=[module(k) for k in ['encoder','decoder','joiner']]
    def diff(got,want):return {'max_abs':float(np.max(np.abs(got-want))),
                              'relative_l2':float(np.linalg.norm(got-want)/np.linalg.norm(want))}
    decoder_comparison=[]
    joiner_comparison=[]
    for y,x,expected_vec,want in zip(f['probe_tokens'],f['probe_encoder'],f['expected_decoder'],f['expected_logits'],strict=True):
        mapped=first('decoder',dec,y[None].astype(np.int32))
        decoder_comparison.append(diff(mapped,expected_vec[None]))
        logit=first('joiner',joi,x[None],mapped)
        joiner_comparison.append(diff(logit,want[None]))
        assert np.argmax(logit)==np.argmax(want)
    table={}
    for row in (MODEL/'tokens.txt').read_text(encoding='utf-8').splitlines():
        t,v=row.rsplit(' ',1)
        table[int(v)]=t.replace('▁',' ',1) if t.startswith('▁') else t
    expected={}
    for log_name in ['fast-01-fp32.jsonl','smoke-01-fp32.jsonl']:
        for line in (BASE/'run-01'/log_name).read_text(encoding='utf8').splitlines():
            item=json.loads(line)
            if item['kind']=='wav':expected[Path(item['wav']).name]=item
    rows=[]
    for wav in [n for n in f.files if n.endswith('.wav')]:
        state=[np.zeros(p['shape'],dtype=p['type']) for p in PORTS['encoder']['input'][1:]]
        history=[-1,0];emitted=[];pvec=first('decoder',dec,np.array([history],dtype=np.int32))
        for feature in f[wav]:
            output,*state=generic('encoder',enc,feature,*state)
            for frame in output[0]:
                logits=first('joiner',joi,frame[None],pvec)
                idx=int(np.argmax(logits))
                if idx not in (0,2):
                    emitted.append(idx);history=history[1:]+[idx]
                    pvec=first('decoder',dec,np.array([history],dtype=np.int32))
        text=''.join(table[i] for i in emitted).lstrip()
        han=r'[\u3400-\u9fff]'
        text=re.sub('(?<='+han+') (?='+han+')','',text)
        text=re.sub(r' (?=[\u3000-\u303f！，：；？.,?!])','',text)
        gold=expected[wav]
        assert gold['steps']==len(f[wav]), (wav,gold['steps'],len(f[wav]))
        rows.append({'file':wav,'mnn':text,'fp32_ort_android':gold['text'],'steps':len(f[wav]),'same':text==gold['text']})
        print(wav, 'matching' if text==gold['text'] else 'different', text,flush=True)
    payload={'runtime':'MNN 3.6.2 Linux x86_64 CPU, 1 thread (correctness only)',
             'decoder_probe':decoder_comparison,'joiner_probe':joiner_comparison,
             'wav_count':len(rows),'transcripts_matching_android_ort':sum(r['same'] for r in rows),'rows':rows}
    (HERE/'logs/host-asr.json').write_text(json.dumps(payload,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    assert max(r['relative_l2'] for r in decoder_comparison+joiner_comparison)<1e-4
if __name__=='__main__':main()
