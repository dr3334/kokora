"""Inspect the actual export, not a hand-written list of operators."""
import argparse
from collections import Counter
from pathlib import Path

import onnx

def describe(value):
    tensor=value.type.tensor_type
    shape=[d.dim_param or (d.dim_value if d.HasField("dim_value") else "?") for d in tensor.shape.dim]
    return f"{value.name}: {onnx.TensorProto.DataType.Name(tensor.elem_type)} {shape}"

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("model",type=Path)
    a=p.parse_args()
    g=onnx.load(a.model,load_external_data=False).graph
    for kind,values in (("IN",g.input),("OUT",g.output)):
        for value in values:
            print(kind,describe(value))
    counts=Counter(n.op_type for n in g.node)
    print(len(g.node),"top-level nodes;",len(counts),"operator types")
    print("Most frequent:",counts.most_common(8))
    print("Operations to inspect:", {k:counts[k] for k in ("Conv","MatMul","Sin","STFT")})
    print("Cut points:")
    for node in g.node:
        for y in node.output:
            if y in ("/encoder/Gather_output_0","/decoder/decoder/Concat_output_0",
                     "/decoder/decoder/generator/conv_post/Conv_output_0","waveform"):
                print(node.op_type,"→",y)

if __name__=="__main__":
    main()
