import sys, unittest
from pathlib import Path
import numpy as np
import onnxruntime as ort
from onnx import helper as H, TensorProto as T
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from gate import duration_gate

class GateTest(unittest.TestCase):
    def test_only_in_range_returns_wave(self):
        d=H.make_tensor_value_info("duration",T.INT64,[None])
        wave=H.make_tensor_value_info("waveform",T.FLOAT,[1,None])
        nodes=[H.make_node("Identity",["duration"],["d"]),H.make_node("Cast",["d"],["f"],to=T.FLOAT),
               H.make_node("Unsqueeze",["f","axis"],["waveform"])]
        g=H.make_graph(nodes,"fixture",[d],[wave],[H.make_tensor("axis",T.INT64,[1],[0])],
                       value_info=[H.make_tensor_value_info("d",T.INT64,[None])])
        m=H.make_model(g,opset_imports=[H.make_opsetid("",20)],ir_version=10)
        duration_gate(m,"d")
        session=ort.InferenceSession(m.SerializeToString(),providers=["CPUExecutionProvider"])
        for total in (199,200,201):
            wave,durs=session.run(None,{"duration":np.array([1,total-1],np.int64)})
            self.assertEqual(wave.shape,(1,2 if total<=200 else 0))
            self.assertEqual(durs.tolist(),[1,total-1])
