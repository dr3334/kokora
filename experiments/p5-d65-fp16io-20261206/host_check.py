"""Host-only check of numeric consequences at the candidate's exact physical ports."""
import json
from pathlib import Path
import numpy as np
from ai_edge_litert.interpreter import Interpreter

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
MODELS = {'fp32': ROOT / 'waveopt/release65/wave.tflite', 'fp16': HERE / 'wave-fp16io.tflite'}


def build(path):
    engine = Interpreter(model_path=str(path), num_threads=4)
    engine.allocate_tensors()
    return engine


def compare(ref, y):
    assert y.shape == ref.shape
    rel = np.linalg.norm(y - ref) / np.linalg.norm(ref)
    return {'snr_db': float(-20 * np.log10(rel)), 'finite': bool(np.isfinite(y).all()),
            'abs_gt_1_samples': int(np.sum(np.abs(y) > 1))}


def main():
    modes = {mode: build(path) for mode, path in MODELS.items()}
    source = ROOT / 'quant/generator/corpus'
    case_rows = [a for a in json.loads((source / 'manifest.json').read_text(encoding='utf-8')) if a['split'] == 'test']
    rows = {}
    for a in case_rows:
        key, samples = a['id'], a['d'] * 600
        modes_raw = {}
        for mode, engine in modes.items():
            for slot, detail in enumerate(engine.get_input_details()):
                value = np.fromfile(source / key / f'in{slot}.f32', dtype='<f4').reshape(detail['shape'])
                engine.set_tensor(detail['index'], value.astype(detail['dtype'], copy=False))
            engine.invoke()
            view = engine.get_tensor(engine.get_output_details()[0]['index'])
            modes_raw[mode] = view.reshape(-1)[:samples].astype(float)
        ref = np.fromfile(ROOT / 'quant/generator/split6/cpu' / f'{key}.f32', dtype='<f4').astype(float)
        rows[key] = {mode + '_vs_device_cpu': compare(ref, y) for mode, y in modes_raw.items()}
        rows[key]['host_fp16_vs_host_fp32'] = compare(modes_raw['fp32'], modes_raw['fp16'])
        rows[key]['samples'] = samples
    (HERE / 'host-check.json').write_text(json.dumps(rows, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(rows, indent=2))


if __name__ == '__main__':
    main()
