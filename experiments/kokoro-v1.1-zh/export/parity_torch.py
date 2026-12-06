"""Official raw ModelScope/Hexgrad checkpoint KModel oracle, no ONNX needed."""
from pathlib import Path
from importlib.metadata import distribution
import json
import sys
import types
import wave
import numpy as np
import torch

# KModel is token-based and does not need KPipeline/spaCy. Load the installed
# upstream model submodule without the package's eager frontend import.
package=types.ModuleType("kokoro")
package.__path__=[str(distribution("kokoro").locate_file("kokoro"))]
sys.modules["kokoro"]=package
from kokoro.model import KModel

HERE=Path(__file__).resolve().parent
SOURCE=HERE.parent/"source"
OUT=HERE/"reference"
SEED=1112602

def save_wav(filename,samples):
    samples=np.asarray(samples).reshape(-1)
    if samples.size==0 or not np.isfinite(samples).all():
        raise ValueError("reference audio invalid")
    q=np.rint(np.clip(samples,-1,1)*32767).astype("<i2")
    with wave.open(str(filename),"wb") as f:
        f.setparams((1,2,24000,0,"NONE","not compressed")); f.writeframes(q.tobytes())

def snr(x,y):
    a,b=x.astype(np.float64),y.astype(np.float64)
    return float(20*np.log10(np.linalg.norm(b)/np.linalg.norm(a-b)))

def main():
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    ck=SOURCE/"kokoro-v1_1-zh.pth"
    model=KModel(repo_id="hexgrad/Kokoro-82M-v1.1-zh", config=str(SOURCE/"config.json"),
                 model=str(ck),disable_complex=False).cpu().eval()
    raw=torch.load(ck,map_location="cpu",weights_only=True)
    actual=model.state_dict()
    trained=0
    for module,tensors in raw.items():
        for key,value in tensors.items():
            target=module+"."+key.removeprefix("module.")
            assert target in actual and torch.equal(actual[target],value),target
            trained+=1
    assert trained==548
    del raw,actual

    results={}
    for j,path in enumerate(sorted(OUT.glob("*-oracle-inputs.npz"))):
        case=path.name.removesuffix("-oracle-inputs.npz")
        x=np.load(path,allow_pickle=False)
        ids,style,speed=(torch.from_numpy(x[name]) for name in ("input_ids","style","speed"))
        with torch.inference_mode():
            torch.manual_seed(SEED+j)
            natural,natural_dur=model.forward_with_tokens(ids,style,speed)
            stft=model.decoder.generator.stft
            original_transform=stft.transform
            ex=torch.from_numpy(x["excitation"])
            # Distinct parity branch: the two graphs consume the identical transform
            # output in order to isolate their trained math and inverse waveform tail.
            def inject(source):
                assert source.ndim==2 and source.shape[-1]==(ex.shape[-1]-1)*5
                return ex[:,:11],ex[:,11:]
            stft.transform=inject
            try:
                torch.manual_seed(SEED+j)
                common,common_dur=model.forward_with_tokens(ids,style,speed)
            finally:
                stft.transform=original_transform
        natural,common=natural.numpy().reshape(-1),common.numpy().reshape(-1)
        assert np.array_equal(natural_dur.numpy(),x["duration"])
        assert np.array_equal(common_dur.numpy(),x["duration"])
        assert len(natural)==len(common)==len(x["wave"])
        corrected=x["wave"]*np.float32(2/3)
        result={"seed_original_stochastic_path":SEED+j,"duration_equal":True,
                "frames":int(sum(x["duration"])),"samples":len(natural),"seconds":len(natural)/24000,
                "common_excitation_official_vs_corrected_onnx_snr_db":snr(corrected,common),
                "common_excitation_official_vs_corrected_onnx_peak_error":float(np.max(np.abs(corrected-common))),
                "native_stochastic_torch_vs_deterministic_onnx_not_a_gate_snr_db":snr(corrected,natural),
                "native_stochastic_peak":float(np.max(np.abs(natural))),"native_stochastic_clips":int(np.count_nonzero(abs(natural)>1))}
        assert result["common_excitation_official_vs_corrected_onnx_snr_db"]>=90,(case,result)
        save_wav(OUT/(case+"-torch-checkpoint-seeded.wav"),natural)
        save_wav(OUT/(case+"-torch-common-excitation.wav"),common)
        results[case]=result
        print(case,result,flush=True)
    assert len(results)==2
    (HERE/"parity-torch.json").write_text(json.dumps(results,indent=2)+"\n",encoding="utf-8")

if __name__=="__main__":
    main()
