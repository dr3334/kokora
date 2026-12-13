"""Build the Turbo CPU prefix and selector template from an existing Titan fast export."""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import onnx

from compact import compact
from decoder import graphs
from graphs import fft, overlap, save, walk


def convert(ready,packed,tail,out):
    out.mkdir(exist_ok=False,parents=True)
    with TemporaryDirectory(dir=out) as td:
        tmp=Path(td)
        m=onnx.load(ready,load_external_data=False)
        fft(m)
        if not any(n.op_type=="PrimeFirst" for n in m.graph.node):
            raise ValueError("Expected the optimized arm64 first-DLA prefetch prefix")
        save(m,tmp/"fft.onnx")
        # Only a validated spectral leaf, inverse basis, window and gain are
        # needed to construct the new selector. Five and seven both suffice.
        t=onnx.load(tail)
        for n in walk(t.graph):
            if n.domain=="org.kokora.neuron" and n.op_type.startswith("NeuronRunBucket"):
                n.op_type=n.op_type.replace("NeuronRunBucket","NeuronRunMasks")
        overlap(t)
        save(t,tmp/"spectrum.onnx")
        graphs(tmp/"fft.onnx",tmp/"spectrum.onnx",tmp)
        compact(tmp/"ready.onnx",packed,out,raw=True)
        (tmp/"tail.onnx").rename(out/"template.onnx")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("ready",type=Path)
    p.add_argument("packed",type=Path)
    p.add_argument("tail",type=Path)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    convert(a.ready,a.packed,a.tail,a.out)
