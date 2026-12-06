"""Cache disjoint calibration ranges; generate full-model static/sensitivity candidates."""
import argparse, json, tempfile
import numpy as np
import onnx
import onnxruntime as ort
from onnxruntime.quantization.calibrate import (MinMaxCalibrater, CalibrationMethod, TensorsData)
from onnxruntime.quantization.qdq_quantizer import QDQQuantizer
from onnxruntime.quantization.quant_utils import QuantType
from onnxruntime.quantization.registry import QDQRegistry, QLinearOpsRegistry
from data import *

# ORT's static default is the union of these two registries.
OPS = sorted(set(QDQRegistry) | set(QLinearOpsRegistry))


class Reader:
    def __init__(self):
        self.keys = iter(k for k in CASES if k.startswith('cal_'))
    def get_next(self):
        key = next(self.keys, None)
        if key:
            print(key, flush=True)
            return feed(key)


def calibrate():
    with tempfile.TemporaryDirectory(dir=HERE) as d:
        local = Path(d)/'input.onnx'
        local.hardlink_to(FP)  # ORT writes a temporary inferred file alongside its input.
        c = MinMaxCalibrater(local, OPS, augmented_model_path=str(Path(d)/'cal.onnx'))
        c.augment_graph()
        opts=ort.SessionOptions()
        opts.intra_op_num_threads=3
        opts.graph_optimization_level=ort.GraphOptimizationLevel.ORT_DISABLE_ALL
        c.infer_session=ort.InferenceSession(c.augmented_model_path,opts,providers=['CPUExecutionProvider'])
        c.collect_data(Reader())
        out={n: [float(np.asarray(v).item()) for v in s.range_value]
             for n,s in c.compute_data().data.items()}
        (HERE/'ranges.json').write_text(json.dumps(out,allow_nan=False))
        print('activation ranges',len(out))


def build(mode):
    ranges=TensorsData(CalibrationMethod.MinMax, {k:tuple(np.array(x,np.float32) for x in v)
        for k,v in json.loads((HERE/'ranges.json').read_text()).items()})
    m=onnx.load(FP)
    ops=OPS if mode.startswith('wide') else ['MatMul','Conv','ConvTranspose','Gemm']
    nodes=[n.name for n in m.graph.node if n.op_type in ops]
    if mode=='encoder':
        nodes=[n for n in nodes if n.startswith('/encoder/bert')]
    if mode=='decoder':
        nodes=[n for n in nodes if n.startswith('/decoder/')]
    if mode=='text':
        nodes=[n for n in nodes if not n.startswith('/decoder/')]
    if mode=='wide_nogen':
        nodes=[n for n in nodes if not n.startswith('/decoder/decoder/generator/')]
    if mode=='wide_gen':
        nodes=[n for n in nodes if n.startswith('/decoder/decoder/generator/')]
    if mode=='wide_noosc':
        nodes=[n for n in nodes if '/generator/m_source/' not in n and '/generator/istft/' not in n]
    if mode=='wide_safe':
        # Keep generator arithmetic in FP; retain 8-bit conv/FC in its learned blocks.
        typed={n.name:n.op_type for n in m.graph.node}
        nodes=[n for n in nodes if '/generator/' not in n or
               (typed[n] in ('Conv','MatMul') and ('/resblocks.' in n or '/noise_res.' in n))]
    if mode=='gen_linear':
        nodes=[n for n in nodes if '/generator/' in n and ('/resblocks.' in n or '/noise_res.' in n)]
    obj=QDQQuantizer(m,True,False,QuantType.QInt8,QuantType.QInt8,ranges,nodes,[],ops,
                     {'ActivationSymmetric':False,'WeightSymmetric':True})
    obj.quantize_model()
    obj.model.save_model_to_file(str(HERE/(mode+'.onnx')),False)
    print(mode,len(nodes),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=['calibrate','wide','wide_nogen','wide_gen','wide_noosc','wide_safe','gen_linear','heavy','encoder','decoder','text'])
    a=p.parse_args()
    if a.mode=='calibrate': calibrate()
    else: build(a.mode)
