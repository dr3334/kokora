"""Reconstruct the failed unscaled candidate's layerwise error and overflow location."""
import json
import numpy as np
import onnx

from build import BASE, MODEL, ROOT
from validate import metrics, source_prefix


def main():
    enc = ROOT/'encoder'
    ref = np.fromfile(enc/'artifacts/trace.f32', dtype='<f4').reshape(16, -1)
    act = np.fromfile(ROOT/'device/observed/albert_l16.trace.f32', dtype='<f4').reshape(ref.shape)
    slices = [('projection', 768), ('context', 768), ('attention_norm', 768),
              ('ffn_in', 2048), ('gelu', 2048)] + [(f'layer_{i+1}', 768) for i in range(12)] + [('output', 512)]
    pos, stats = 0, {}
    for name, width in slices:
        r, a = ref[:, pos:pos+width], act[:, pos:pos+width]
        stats[name] = {'relative_l2': metrics(r, a)['relative_l2'],
                       'bos_relative_l2': metrics(r[0], a[0])['relative_l2']}
        pos += width
    assert pos == ref.shape[-1]
    n = BASE.rstrip('/') + '_10/Add_output_0'
    sess = source_prefix(onnx.load(MODEL), {n:[1,16,768]})
    raw = sess.run(None, {'input_ids': np.load(ROOT/'baseline/fixture/input_ids.npy')})[0]
    centered = raw - raw.mean(-1, keepdims=True)
    i = np.unravel_index(abs(centered).argmax(), centered.shape)
    sq = centered * centered
    stats['residual'] = {'tensor':n, 'max_abs_index':list(map(int,i)), 'centered':float(centered[i]),
                         'square':float(sq[i]), 'n_above_fp16_max':int((sq > 65504.).sum())}
    (enc/'artifacts/overflow_diagnosis.json').write_text(json.dumps(stats, indent=2) + '\n')


if __name__ == '__main__':
    main()
