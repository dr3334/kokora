"""Compare release-layout graph with independently exported v1.1-zh ONNX."""
import json
from pathlib import Path
import wave
import numpy as np
import onnx
from onnx import TensorProto, helper
import onnxruntime as ort

HERE=Path(__file__).resolve().parent
TEST=HERE.parent/"fixtures/cases"
CASES=("zh_short","zh_medium_short","zh_medium")
CUT={
 "canonical":{
    "duration":("/encoder/Gather_output_0",[None]),
    "acoustic":("/decoder/decoder/decode.3/Div_4_output_0",[1,512,None]),
    "excitation":("/decoder/decoder/generator/Concat_3_output_0",[1,22,None]),
    "style":("/decoder/Slice_output_0",[1,128]),
    "spectral":("/decoder/decoder/generator/conv_post/Conv_output_0",[1,22,None]),
 },
 "community":{
    "duration":("duration",[None]),
    "acoustic":("/decoder/decode.3/Mul_output_0",[1,512,None]),
    "excitation":("/decoder/generator/Concat_1_output_0",[1,22,None]),
    "style":("/Slice_2_output_0",[1,128]),
    "spectral":("/decoder/generator/conv_post/Conv_output_0",[1,22,None]),
 },
}

def create(path, layout, shared_excitation=False):
    m=onnx.load(path)
    g=m.graph
    names=["waveform"]
    base={x.name for x in g.output}
    ex=CUT[layout]["excitation"][0]
    for role,(name,shape) in CUT[layout].items():
        names.append(name)
        if name not in base:
            infer=TensorProto.INT64 if role=="duration" else TensorProto.FLOAT
            g.output.append(helper.make_tensor_value_info(name,infer,shape))
    if shared_excitation:
        for n in g.node:
            if ex in n.output:
                assert len(n.output)==1
                n.CopyFrom(helper.make_node("Identity",["same_excitation"],[ex],name="parity excitation"))
                break
        else:raise ValueError("No excitation producer")
        g.input.append(helper.make_tensor_value_info("same_excitation",TensorProto.FLOAT,[1,22,None]))
    opts=ort.SessionOptions()
    opts.intra_op_num_threads=2
    opts.inter_op_num_threads=1
    opts.log_severity_level=3
    return ort.InferenceSession(m.SerializeToString(),sess_options=opts,
                                providers=["CPUExecutionProvider"]),names

def metrics(got,ref):
    if got.shape!=ref.shape:
        raise ValueError(f"Wave/probe shapes disagree {got.shape} vs {ref.shape}")
    if not np.isfinite(got).all() or not np.isfinite(ref).all():
        raise ValueError("Nonfinite parity sample")
    a,b=got.astype(np.float64),ref.astype(np.float64)
    delta=a-b
    err=np.linalg.norm(delta)
    signal=np.linalg.norm(b)
    return {"shape":list(got.shape),"peak_delta":float(np.max(np.abs(delta))),
            "relative_l2":float(err/signal) if signal else None,
            "snr_db":float(20*np.log10(signal/err)) if err and signal else None,
            "exact":bool(np.array_equal(got,ref))}

def feed(case):
    root=TEST/case/"onnx"
    return {p:np.load(root/(p+".npy"),allow_pickle=False) for p in ("input_ids","style","speed")}

def official_istft(spectral):
    # Official KModel's default TorchSTFT.inverse (non-export path):
    # one-sided complex inverse FFT, periodic Hann, normed overlap-add, center crop.
    magnitude=np.exp(spectral[0,:11].astype(np.float64))
    phase=np.sin(spectral[0,11:].astype(np.float64))
    frames=np.fft.irfft(magnitude*np.exp(1j*phase),n=20,axis=0)
    window=0.5-0.5*np.cos(2*np.pi*np.arange(20)/20)
    total=(frames.shape[1]-1)*5+20
    accum=np.zeros(total)
    envelope=np.zeros(total)
    for k in range(frames.shape[1]):
        start=k*5
        accum[start:start+20]+=frames[:,k]*window
        envelope[start:start+20]+=window*window
    return accum[10:-10]/envelope[10:-10]

def wav(name,samples):
    out=HERE/"reference"
    out.mkdir(exist_ok=True)
    out=out/(name+".wav")
    pcm=np.rint(np.clip(samples,-1,1)*32767).astype("<i2")
    with wave.open(str(out),"wb") as f:
        f.setparams((1,2,24000,0,"NONE","not compressed"))
        f.writeframes(pcm.tobytes())

def main():
    ca=HERE/"model.onnx"
    co=HERE/"modelscope-onnx.onnx"
    base,names=create(ca,"canonical")
    model_outputs={}
    for case in CASES:
        x=feed(case)
        y=base.run(names,x)
        y2=base.run(["waveform"],x)
        assert np.array_equal(y[0],y2[0]), "Canonical stimulus not deterministic"
        assert len(y[1])==x["input_ids"].shape[-1]
        assert y[0].shape==(1,int(y[1].sum())*600)
        model_outputs[case]=y
        print(case,"canonical shape",[z.shape for z in y],flush=True)
    del base
    independent,names=create(co,"community")
    rows={}
    for case,y in model_outputs.items():
        z=independent.run(names,feed(case))
        ref=official_istft(y[5])
        if case in ("zh_short","zh_medium_short"):
            wav(case+"-independent-hann-istft",ref)
        rows[case]={"frames":int(y[1].sum()),"duration":list(map(int,y[1])),
                    "duration_equal_with_community":bool(np.array_equal(y[1],z[1])),
                    "acoustic":metrics(y[2],z[2]),"style":metrics(y[4],z[4]),
                    "release_vs_default_istft_rms_ratio":float(np.linalg.norm(y[0].ravel().astype(np.float64))/np.linalg.norm(ref)),
                    "canonical_vs_independent_default_istft_math":metrics(y[0].ravel(),ref),
                    "two_thirds_canonical_vs_default_istft_math":metrics(y[0].ravel()*np.float32(2/3),ref),
                    "independent_stochastic_waveform_not_waveform_gate":metrics(y[0].ravel(),z[0].ravel())}
        print(case,"independent dynamics",rows[case],flush=True)
        assert rows[case]["duration_equal_with_community"]
    del independent
    shared,names=create(co,"community",True)
    for case,y in model_outputs.items():
        x=feed(case)
        x["same_excitation"]=y[3]
        z=shared.run(names,x)
        rows[case]["common_excitation_spectral"]=metrics(y[5],z[5])
        rows[case]["common_excitation_waveform"]=metrics(y[0].ravel(),z[0].ravel())
        print(case,"fixed excitation",rows[case]["common_excitation_spectral"],
              rows[case]["common_excitation_waveform"],flush=True)
    (HERE/"parity-onnx.json").write_text(json.dumps(rows,indent=2)+"\n",encoding="utf-8")
    for case,metrics_for_case in rows.items():
        assert metrics_for_case["common_excitation_spectral"]["snr_db"]>=110, case
        assert metrics_for_case["two_thirds_canonical_vs_default_istft_math"]["snr_db"]>=100, case

if __name__=="__main__":
    main()
