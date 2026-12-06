"""Replay real cut features in the original ONNX duration branch, without a vocoder."""
import argparse
import json
from pathlib import Path

import numpy as np
import onnx
from onnx import helper as h
import onnxruntime as ort

from build import MODEL, OUT

DUR = '/encoder/Gather_output_0'


def duration_branch(source, length):
    need, keep = {DUR}, []
    for n in reversed(source.graph.node):
        if OUT in n.output:  # Supplied as an external tensor, not recomputed.
            continue
        if need.intersection(n.output):
            keep.append(n)
            need.update(n.input)
    inputs = [v for v in source.graph.input if v.name in need]
    inputs.append(h.make_tensor_value_info(OUT, onnx.TensorProto.FLOAT, [1, length, 512]))
    dur = next(v for v in source.graph.value_info if v.name == DUR)
    g = h.make_graph(keep[::-1], 'duration_from_cut', inputs, [dur],
                     [p for p in source.graph.initializer if p.name in need])
    m = h.make_model(g, opset_imports=source.opset_import)
    m.ir_version = source.ir_version
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    return ort.InferenceSession(m.SerializeToString(), opts, providers=['CPUExecutionProvider'])


def main(args):
    ids = np.load(args.fixture/'input_ids.npy')
    s = duration_branch(onnx.load(MODEL), ids.shape[1])
    feed = {i.name: np.load(args.fixture / (i.name+'.npy')) for i in s.get_inputs() if i.name != OUT}
    values = {}
    for name, path in [('source', args.reference), ('device', args.actual)]:
        feed[OUT] = np.fromfile(path, dtype='<f4').reshape(1, ids.size, 512)
        values[name] = s.run(None, feed)[0].ravel().tolist()
    values['equal'] = values['source'] == values['device']
    text = json.dumps(values, indent=2) + '\n'
    args.output.write_text(text)
    print(values)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for n in ['fixture', 'reference', 'actual', 'output']:
        p.add_argument(n, type=Path)
    main(p.parse_args())
