"""Start loading the first DLA at the duration gate without changing that predicate."""
from pathlib import Path
import argparse
import onnx
from onnx import helper as h, TensorProto as T

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("src", type=Path)
    p.add_argument("dst", type=Path)
    args = p.parse_args()
    m = onnx.load(args.src, load_external_data=False)
    g = m.graph
    i, = (j for j, n in enumerate(g.node) if n.name == "render_or_split")
    if list(g.node[i].input) != ["smart/fits"] or not any("smart/sum" in n.output for n in g.node[:i]):
        raise ValueError("Missing duration gate")
    g.node[i].input[0] = "smart/primed"
    g.node.insert(i, h.make_node("PrimeFirst", ["smart/fits", "smart/sum"], ["smart/primed"],
                                 name="overlap_first_load", domain="org.kokora.neuron"))
    g.value_info.append(h.make_tensor_value_info("smart/primed", T.BOOL, []))
    if not any(d.domain == "org.kokora.neuron" for d in m.opset_import):
        m.opset_import.append(h.make_opsetid("org.kokora.neuron", 1))
    with args.dst.open("xb") as f:
        f.write(m.SerializeToString())
