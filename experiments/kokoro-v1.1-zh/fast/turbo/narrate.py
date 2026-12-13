"""Build the optional six-second duration gate, never overwrite the normal prefix."""
import argparse
from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper as nh

from graphs import walk,save


def extend(source,output):
    # Preserve the original external-data layout. The second prefix points
    # at the same packed.data in its destination directory.
    graph=onnx.load(source,load_external_data=False)
    g=graph.graph
    cap,=(t for t in g.initializer if t.name=="smart/max_d")
    assert nh.to_array(cap).shape==() and int(nh.to_array(cap))==200 and cap.data_type==onnx.TensorProto.INT64
    consumers=[n for n in walk(g) if cap.name in n.input]
    assert len(consumers)==2 and {tuple(n.input) for n in consumers}=={
        ("smart/max","smart/max_d"),("smart/sum","smart/max_d")}
    assert all(n.op_type=="LessOrEqual" for n in consumers)
    assert [t.name for t in g.input]==["input_ids","style","speed"]
    assert any(n.name=="render_or_split" and n.op_type=="If" for n in g.node)
    if g.output[0].name=="acoustic":
        assert any(n.op_type=="PrimeFirst" for n in g.node)
        assert g.output[0].type.tensor_type.shape.dim[1].dim_value==514
    else:
        assert g.output[0].name=="waveform" and not any(n.domain=="org.kokora.neuron" for n in walk(g))
    assert not any(p.key=="zh11.frame_limit" for p in graph.metadata_props)
    cap.CopyFrom(nh.from_array(np.array(240,np.int64),cap.name))
    graph.metadata_props.add(key="zh11.frame_limit",value="240")
    save(graph,output)
    onnx.checker.check_model(str(output))
    print(source,"->",output,"240 frames")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("source",type=Path)
    p.add_argument("output",type=Path)
    a=p.parse_args()
    extend(a.source,a.output)
