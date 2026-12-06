"""Isolate the original STFT/transpose/gather for direct numerical checks."""
import sys
from pathlib import Path
import onnx
from onnx import TensorProto as T, helper as h
from rewrite import rewrite_parallel_stft

root=Path(__file__).resolve().parents[1]
g=onnx.load(root/'hybrid/build/bucket.onnx')
st,=[n for n in g.graph.node if n.op_type=='STFT']
tr,=[n for n in g.graph.node if st.output[0] in n.input]
parts=[n for n in g.graph.node if tr.output[0] in n.input]
nodes=[st,tr,*parts]; uses={arg for n in nodes for arg in n.input}
sub=h.make_model(h.make_graph(nodes,'original_cut',[h.make_tensor_value_info(st.input[0],T.FLOAT,[1,'samples'])],
    [h.make_tensor_value_info(n.output[0],T.FLOAT,[1,11,'frames']) for n in parts],
    [t for t in g.graph.initializer if t.name in uses]),opset_imports=[i for i in g.opset_import if i.domain==''])
sub.ir_version=g.ir_version
d=root/'cpuopt/build';onnx.save(sub,d/'cut.onnx')
onnx.save(rewrite_parallel_stft(sub),d/'cut_neon.onnx')
