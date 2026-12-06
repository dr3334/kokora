"""Export the fixed-length PL-BERT floating-point encoder from Kokoro v1.0 ONNX."""
import argparse
from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper
from tflite_graph import Graph

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / 'models/kokoro-v1.0/onnx/model.onnx'
BASE = '/encoder/bert/encoder/albert_layer_groups.0/albert_layers.0/'
INP = '/encoder/bert/embeddings/LayerNorm/LayerNormalization_output_0'
OUT = '/encoder/bert_encoder/Add_output_0'
MASK = '/encoder/bert/Where_2_output_0'


def build(src, length, layers, trace=False):
    if not 2 <= length <= 512:
        raise ValueError('Kokoro v1.0 position embeddings require 2 <= length <= 512 (including boundaries)')
    graph = src.graph
    w = {p.name: p for p in graph.initializer}
    nodes = {n.name: n for n in graph.node}
    g = Graph()

    def val(name):
        return numpy_helper.to_array(w[name])

    def fc(x, prefix, name=None):
        weights = nodes[prefix + '/MatMul'].input[1]
        bias = next(k for k in nodes[prefix + '/Add'].input if k in w)
        # ONNX MatMul stores weights [in,out]; TFLite FC expects [out,in].
        return g.op('FULLY_CONNECTED', [x, g.const(weights, val(weights).T), g.const(bias, val(bias))],
                    [1, length, w[bias].dims[0]], 'FullyConnected', version=5, KeepNumDims=True, name=name)

    def op2(op, x, y, shape):
        return g.op(op, [x, y], shape, op.title())

    def scalar(x):
        return g.const(f'const_{x}', x)

    def norm(x, path, shape):
        n = nodes[path + '/LayerNormalization']
        eps = next(a.f for a in n.attribute if a.name == 'epsilon')
        mean_shape = shape[:-1] + [1]
        axis = g.int_const([len(shape) - 1])
        def mean(v):
            return g.op('MEAN', [v, axis], mean_shape, 'Reducer', KeepDims=True)
        # The BOS channel can exceed 256 before the 11th FFN's norm.
        # Scaling both the centered value and epsilon preserves the norm but
        # prevents squared activations from overflowing the FP16 MDLA range.
        centered = op2('MUL', op2('SUB', x, mean(x), shape), scalar(0.125), shape)
        var = mean(op2('MUL', centered, centered, shape))
        invstd = g.op('RSQRT', [op2('ADD', var, scalar(eps / 64.), mean_shape)], mean_shape)
        z = op2('MUL', centered, invstd, shape)
        return op2('ADD', op2('MUL', z, g.const(n.input[1], val(n.input[1])), shape),
                   g.const(n.input[2], val(n.input[2])), shape)

    def reshape(x, shape):
        return g.op('RESHAPE', [x, g.int_const(shape)], shape, 'Reshape')

    def transpose(x, perm, shape):
        return g.op('TRANSPOSE', [x, g.int_const(perm)], shape, 'Transpose')

    hidden, ff = [1, length, 768], [1, length, 2048]
    heads, tokens = [1, 12, length, 64], [1, length, 12, 64]
    scores = [1, 12, length, length]
    inp = g.tensor(INP, [1, length, 128])
    x = fc(inp, '/encoder/bert/encoder/embedding_hidden_mapping_in')
    # Upstream export explicitly constructs an all-valid mask (no padding).
    # Validate its actual values with the original ONNX in validate.py.
    taps = [(x, 768)]
    for layer in range(layers):
        def project(which):
            h = fc(x, BASE + 'attention/' + which)
            return transpose(reshape(h, tokens), [0, 2, 1, 3], heads)
        q, k, v = [project(which) for which in ('query', 'key', 'value')]
        scale = scalar(64 ** -0.25)
        q, k = [op2('MUL', a, scale, heads) for a in (q, k)]
        logits = g.op('BATCH_MATMUL', [q, k], scores, 'BatchMatMul', AdjY=True)
        prob = g.op('SOFTMAX', [logits], scores, 'Softmax', Beta=1.)
        ctx = g.op('BATCH_MATMUL', [prob, v], heads, 'BatchMatMul')
        ctx = reshape(transpose(ctx, [0, 2, 1, 3], tokens), hidden)
        att = norm(op2('ADD', fc(ctx, BASE + 'attention/dense'), x, hidden),
                   BASE + 'attention/LayerNorm', hidden)
        h = fc(att, BASE + 'ffn')
        # ONNX's GELU is the tanh approximation. Multiply by 0.044715 before
        # taking the third power to avoid a needless FP16 cubic overflow.
        h2 = op2('MUL', h, h, ff)
        factor = op2('ADD', scalar(1.), op2('MUL', h2, scalar(0.044715), ff), ff)
        arg = op2('MUL', op2('MUL', factor, h, ff), scalar(0.7978845608), ff)
        gelu = op2('MUL', op2('MUL', h, scalar(0.5), ff),
                   op2('ADD', scalar(1.), g.op('TANH', [arg], ff), ff), ff)
        x = norm(op2('ADD', fc(gelu, BASE + 'ffn_output'), att, hidden),
                 BASE + 'full_layer_layer_norm', hidden)
        if trace and layer == 0:
            taps.extend([(ctx, 768), (att, 768), (h, 2048), (gelu, 2048)])
        if trace:
            taps.append((x, 768))
    out = fc(x, '/encoder/bert_encoder', name=OUT) if layers == 12 else x
    if trace:
        taps.append((out, 512 if layers == 12 else 768))
        out = g.op('CONCATENATION', [v for v, _ in taps],
                   [1, length, sum(d for _, d in taps)], 'Concatenation', Axis=2)
    return g.finish(inp, out)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--model', type=Path, default=MODEL)
    ap.add_argument('--length', type=int, default=16)
    ap.add_argument('--layers', type=int, choices=range(1, 13), default=12)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--trace', action='store_true', help='pack intermediate activations for diagnostics')
    a = ap.parse_args()
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_bytes(build(onnx.load(a.model), a.length, a.layers, a.trace))
