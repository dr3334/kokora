"""Compare fixed-length encoder with original ONNX and prepare on-device raw I/O."""
import argparse
import json
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from ai_edge_litert.interpreter import Interpreter
from onnx import helper as oh, TensorProto

from build import INP, OUT, MASK, BASE, MODEL, ROOT


def source_prefix(src, outputs):
    """Take only ancestors of the requested cut; do not execute the stochastic vocoder."""
    used = set(outputs)
    nodes = []
    for n in reversed(src.graph.node):
        if used.intersection(n.output):
            nodes.append(n)
            used.update(n.input)
    ins = [v for v in src.graph.input if v.name in used]
    assert [i.name for i in ins] == ['input_ids']
    tensors = [v for v in src.graph.initializer if v.name in used]
    infos = [oh.make_tensor_value_info(n, TensorProto.FLOAT, s) for n, s in outputs.items()]
    m = oh.make_model(oh.make_graph(nodes[::-1], 'source_prefix', ins, infos, tensors),
                      opset_imports=src.opset_import)
    m.ir_version = src.ir_version
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    return ort.InferenceSession(m.SerializeToString(), options, providers=['CPUExecutionProvider'])


def metrics(ref, actual):
    a, b = ref.astype('float64').ravel(), actual.astype('float64').ravel()
    return {'size': a.size, 'max_abs': float(np.max(np.abs(a-b))),
            'rmse': float(np.sqrt(np.mean((a-b)**2))),
            'relative_l2': float(np.linalg.norm(a-b) / np.linalg.norm(a)),
            'cosine': float((a @ b) / (np.linalg.norm(a) * np.linalg.norm(b)))}


def validate(args):
    tokens = np.load(args.tokens)
    length = tokens.shape[1]
    out = OUT if args.layers == 12 else BASE + ('full_layer_layer_norm' if args.layers == 1 else
          f'full_layer_layer_norm_{args.layers - 1}') + '/LayerNormalization_output_0'
    dims = 512 if args.layers == 12 else 768
    sess = source_prefix(onnx.load(args.model), {INP: [1,length,128], out: [1,length,dims],
                                                 MASK: [1,1,length,length]})
    interpreter = Interpreter(model_path=str(args.tflite), num_threads=2)
    interpreter.allocate_tensors()
    i, o = interpreter.get_input_details()[0], interpreter.get_output_details()[0]
    args.dir.mkdir(exist_ok=True, parents=True)
    stats = {}
    for key, ids in [('fixture', tokens), ('reverse_interior', np.concatenate(
              [tokens[:,:1], tokens[:,1:-1][:,::-1], tokens[:,-1:]], axis=1))]:
        inp, ref, mask = sess.run(None, {'input_ids': ids})
        assert np.all(mask == 0), 'only all-valid masks are supported'
        assert inp.shape == tuple(i['shape']) and ref.shape == tuple(o['shape'])
        interpreter.set_tensor(i['index'], inp)
        interpreter.invoke()
        actual = interpreter.get_tensor(o['index'])
        stats[key] = metrics(ref, actual)
        if key == 'fixture':
            inp.tofile(args.dir / 'input.f32')
            ref.tofile(args.dir / 'reference.f32')
    print(json.dumps(stats, indent=2))
    (args.dir / 'host_equivalence.json').write_text(json.dumps(stats, indent=2) + '\n')
    assert all(m['relative_l2'] < 2e-5 for m in stats.values())


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--model', type=Path, default=MODEL)
    ap.add_argument('--tflite', type=Path, default=ROOT/'encoder/artifacts/albert_stable_l16.tflite')
    ap.add_argument('--tokens', type=Path, default=ROOT/'baseline/fixture/input_ids.npy')
    ap.add_argument('--dir', type=Path, default=ROOT/'encoder/artifacts')
    ap.add_argument('--layers', type=int, default=12)
    validate(ap.parse_args())
