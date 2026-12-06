"""Serialize the three model inputs without NumPy headers for the Android CLI."""
from pathlib import Path
import argparse
import numpy as np

def prepare(source, dest):
    dest.mkdir(parents=True, exist_ok=True)
    for name, dtype in [("input_ids","<i8"),("style","<f4"),("speed","<f4")]:
        a = np.load(source / (name+".npy"), allow_pickle=False)
        if (a.dtype != np.dtype(dtype) or
            (name == "input_ids" and (a.ndim != 2 or a.shape[0] != 1 or a.shape[1] < 2)) or
            (name == "style" and a.shape != (1,256)) or
            (name == "speed" and a.shape != (1,))):
            raise ValueError(f"Unexpected {name}: {a.shape} {a.dtype}")
        a.tofile(dest / (name+".bin"))

if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("source",type=Path); p.add_argument("dest",type=Path)
    args=p.parse_args(); prepare(args.source,args.dest)
