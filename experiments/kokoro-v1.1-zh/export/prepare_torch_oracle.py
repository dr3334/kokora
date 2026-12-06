"""Small cross-venv fixture bundle: flow traces from the canonical ONNX."""
from pathlib import Path
import numpy as np
from parity_onnx import HERE,create,feed

def main():
    ses,names=create(HERE/"model.onnx","canonical")
    d=HERE/"reference"
    d.mkdir(exist_ok=True)
    for case in ("zh_short","zh_medium_short"):
        x=feed(case)
        wave,duration,_,excitation,_,_=ses.run(names,x)
        np.savez(d/(case+"-oracle-inputs.npz"),**x,wave=wave.reshape(-1),duration=duration,excitation=excitation)

if __name__=="__main__":
    main()
