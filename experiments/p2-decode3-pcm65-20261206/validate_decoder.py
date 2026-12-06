"""Desktop numerical comparison and physical-buffer fixtures for the real D65 experiment."""
import json
from pathlib import Path
import sys
import numpy as np
import onnx
import onnxruntime as ort
from ai_edge_litert.interpreter import Interpreter
from build_decoder import ROOT,MODEL,BASE,D,C,META,LOW,ACOUSTIC,STFT,STYLE

HERE=Path(__file__).parent
FIX=ROOT/'quant/generator/corpus'
sys.path.insert(0,str(ROOT/'vocoder'))
from bucket import pack

def lite(path):
    i=Interpreter(model_path=str(path),num_threads=4)
    i.allocate_tensors()
    return i

def run(i,inputs):
    for desc,arr in zip(i.get_input_details(),inputs,strict=True):
        assert tuple(desc['shape'])==arr.shape and desc['dtype']==arr.dtype
        i.set_tensor(desc['index'],arr)
    i.invoke()
    return i.get_tensor(i.get_output_details()[0]['index'])

def metrics(gold,new):
    gold,new=gold.astype('float64'),new.astype('float64')
    assert gold.shape==new.shape and np.isfinite(new).all()
    error=new-gold
    rel=np.linalg.norm(error)/np.linalg.norm(gold)
    return {'relative_l2':float(rel),'snr_db':float(-20*np.log10(rel)),
            'max_abs_error':float(np.max(np.abs(error))),
            'clipped_ref':int((np.abs(gold)>=1).sum()),'clipped_cand':int((np.abs(new)>=1).sum())}

def main():
    m=onnx.load(MODEL)
    names=[LOW,ACOUSTIC,STFT,STYLE,'waveform']
    info={p.name:p for p in m.graph.value_info}
    m.graph.output.extend(info[n] for n in names[:-1])
    opt=ort.SessionOptions()
    opt.intra_op_num_threads=4
    cpu=ort.InferenceSession(m.SerializeToString(),opt,providers=['CPUExecutionProvider'])
    del m
    app=[lite(HERE/'decode3_prefix.tflite'),lite(HERE/'decode3_pcm65.tflite'),lite(BASE)]
    cases=[(p['id'],p['voice'],p['d'],FIX/p['id'],FIX/p['id']/'style.bin') for p in
           json.loads((FIX/'manifest.json').read_text(encoding='utf-8')) if p['split']=='test']
    cases.append(('d26','af_heart',26,ROOT/'waveopt/inputs/d26',None))
    cases.append(('d33','af_heart',33,HERE/'smart_inputs/d33',None))
    results=[]
    for case,voice,d,feed_at,style_at in cases:
        ids=np.fromfile(feed_at/'input_ids.bin','<i8').reshape(1,-1)
        speed=np.fromfile(feed_at/'speed.bin','<f4')
        if style_at is None:
            voicebank=np.fromfile(ROOT/'models/kokoro-v1.0/voices/af_heart.bin','<f4').reshape(-1,1,256)
            style=voicebank[ids.size]
            ids=np.pad(ids,((0,0),(1,1)))
        else:
            style=np.fromfile(style_at,'<f4').reshape(1,256)
        x,aco,stft,sty,gold=cpu.run(names,{'input_ids':ids,'speed':speed,'style':style})
        assert x.shape==(1,C,d) and aco.shape==(1,512,2*d) and gold.size==600*d
        xfull=np.pad(x,((0,0),(0,0),(0,D-d)))
        baseline=pack(aco,stft,sty,capacity=D)
        candidate=[xfull,*baseline[1:]]
        diag=run(app[0],[xfull,baseline[2],baseline[3]]).reshape(2*D,512).T[None]
        aerr=metrics(aco,diag[:,:,:2*d])
        assert aerr['relative_l2']<1e-5 and not np.any(diag[:,:,2*d:])
        for key in ('clipped_ref','clipped_cand'): del aerr[key]
        cand_wave=run(app[1],candidate).reshape(1,-1)[:,:600*d]
        base_wave=run(app[2],baseline).reshape(1,-1)[:,:600*d]
        row=dict(id=case,voice=voice,d=d,samples=gold.size,prefix=aerr,
                 pcm_vs_stock_litert=metrics(base_wave,cand_wave),
                 pcm_vs_fp32_onnx=metrics(gold,cand_wave),
                 stock_pcm_vs_fp32_onnx=metrics(gold,base_wave))
        assert row['pcm_vs_stock_litert']['snr_db']>=95 and row['pcm_vs_fp32_onnx']['snr_db']>=35
        print(json.dumps(row),flush=True)
        results.append(row)
        dest=HERE/'buffers'/case
        dest.mkdir(parents=True,exist_ok=True)
        xfull.astype('<f4').tofile(dest/'candidate_in0.f32')
        for i,arr in enumerate(baseline):
            arr.astype('<f4').tofile(dest/f'in{i}.f32')
        for label,arr in {'cpu':gold,'stock_litert':base_wave,'candidate_litert':cand_wave}.items():
            arr.astype('<f4').tofile(dest/f'{label}.f32')
    (HERE/'desktop.json').write_text(json.dumps(results,indent=2)+'\n')

if __name__=='__main__':
    main()


