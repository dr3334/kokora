"""Do not equate 8-bit file names or QDQ node counts with integer execution."""
import argparse, collections, json
import numpy as np
import onnx
from data import HERE, FP


def audit(mode):
    src=FP if mode=='fp32' else HERE/(mode+'.onnx')
    m=onnx.load(src)
    operators=collections.Counter(n.op_type for n in m.graph.node)
    payload=collections.Counter()
    for t in m.graph.initializer:
        dtype=onnx.helper.tensor_dtype_to_np_dtype(t.data_type)
        payload[dtype.name]+=int(np.prod(t.dims,dtype=np.int64))*dtype.itemsize
    sig=json.loads((HERE/'results'/mode/'kernels.json').read_text())
    kernels=collections.Counter()
    for v in sig:kernels[v['op']]+=v['count']
    tagged=collections.Counter()
    for v in sig:
        op=v['op']
        if op.startswith('QLinear') or op=='QGemm' or op=='QuantizeLinear' or op=='DequantizeLinear' or op.startswith('DynamicQuantize') or 'Integer' in op:
            tagged[op]+=v['count']
    out={'mode':mode, 'bytes':src.stat().st_size,'graph_nodes':len(m.graph.node),
         'graph_ops':dict(operators),'initializer_payload_bytes':dict(payload),
         'mac_bias_note':'Integer operators permit wider accumulation and int32 bias. Scales are float metadata.',
         'executed_kernel_nodes':sum(kernels.values()),'executed_ops':dict(kernels),
         'explicit_quantization_ops':dict(tagged),'profiled_interface_source':'kernels.json'}
    (HERE/'results'/mode/'audit.json').write_text(json.dumps(out,indent=2))
    print(mode,src.stat().st_size,dict(payload),dict(tagged))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('models',nargs='+')
    for s in p.parse_args().models:audit(s)
