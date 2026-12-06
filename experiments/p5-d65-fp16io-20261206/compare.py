"""Run isolated D65 FP32- vs FP16-port PCM checks on the connected MT6897."""
import argparse
import json
from pathlib import Path
import re
from shlex import quote
import subprocess

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OLD = ROOT / 'quant/generator/split6'
PORTS = {'fp32': (989652, 156000), 'fp16': (494826, 78000)}
MODES = {'fp32': (ROOT / 'waveopt/b65/bucket.onnx', ROOT / 'waveopt/release65/wave.dla'),
         'fp16': (HERE / 'bucket-fp16io.onnx', HERE / 'generator_65.dla')}
IDS = ['test0', 'test1', 'test2', 'test3', 'new0', 'new1']


def run_host(*cmd):
    return subprocess.run(cmd, check=True, capture_output=True, text=True, encoding='utf-8').stdout


def verify(rows, mode, graph, cases, n):
    assert len(rows) == n, rows
    for r, case in zip(rows, cases, strict=True):
        assert r['npu_runs'] == 1, r
        if graph == 'bucket':
            assert r['last_archive'] == 'generator_65.dla', r
        else:
            assert r['duration_only_runs'] == 0 and len(r['segments']) == 1, r
        assert (r['input_bytes'], r['output_bytes']) == PORTS[mode], r
        assert r['samples'] == case['d'] * 600, r


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--serial', required=True, help='Authorized MT6897 test device')
    p.add_argument('--dest', type=Path, required=True, help='New folder for raw results')
    p.add_argument('--binary', type=Path, default=ROOT / 'hybrid/build/kokora')
    p.add_argument('--runs', type=int, default=8, help='Samples per ABBA–BAAB block (4 blocks per mode)')
    p.add_argument('--graph', choices=['bucket', 'smart'], default='bucket',
                   help='bucket runs all 6 holdouts; smart uses the shared d65 performance input only')
    args = p.parse_args()
    assert args.runs > 0
    args.dest.mkdir(parents=True, exist_ok=False)
    to_run = IDS if args.graph == 'bucket' else ['d65']
    timed_case = to_run[0]
    if args.graph == 'smart':
        MODES['fp32'] = (ROOT / 'hybrid/build/smart.onnx', MODES['fp32'][1])
        MODES['fp16'] = (HERE / 'smart-fp16io.onnx', MODES['fp16'][1])
    corpus = json.loads((ROOT / 'quant/generator/corpus/manifest.json').read_text(encoding='utf-8'))
    extra = json.loads((OLD / 'fresh.json').read_text(encoding='utf-8'))
    cases = {r['id']: r for r in corpus if r['id'] in to_run}
    cases.update({r['case']: r for r in extra if r['case'] in to_run})
    if args.graph == 'smart':
        cases['d65'] = {'d': 65, 'voice': 'af_heart'}

    def adb(*argv):
        return run_host('adb', '-s', args.serial, *map(str, argv)).strip()

    def shell(cmd):
        return adb('shell', cmd)

    remote = shell('mktemp -d /data/local/tmp/kokora.p5d65.XXXXXX')
    assert re.fullmatch(r'/data/local/tmp/kokora\.p5d65\.[A-Za-z0-9]+', remote), remote
    (args.dest / 'remote.txt').write_text(remote + '\n', encoding='utf-8')
    shell(f'cd {remote} && mkdir fp32 fp16 inputs')
    adb('push', args.binary, f'{remote}/kokora')
    adb('push', ROOT / 'hybrid/build/jni/arm64-v8a/libonnxruntime.so', f'{remote}/libonnxruntime.so')
    shell(f'chmod 755 {remote}/kokora')
    for mode, (graph, dla) in MODES.items():
        adb('push', graph, f'{remote}/{mode}/{args.graph}.onnx')
        adb('push', dla, f'{remote}/{mode}/generator_65.dla')
    if args.graph == 'smart':
        from_dir = ROOT / 'waveopt/inputs/d65'
        shell(f'mkdir {remote}/inputs/d65')
        for filename in ('input_ids.bin', 'cuts.bin', 'speed.bin'):
            adb('push', from_dir / filename, f'{remote}/inputs/d65/{filename}')
        voice = ROOT / 'models/kokoro-v1.0/voices/af_heart.bin'
        adb('push', voice, f'{remote}/inputs/d65/voice.bin')
    else:
        for key in to_run:
            shell(f'mkdir {remote}/inputs/{key}')
            from_dir = (ROOT / 'quant/generator/corpus' if key.startswith('test') else OLD) / key
            for filename in ('input_ids.bin', 'style.bin', 'speed.bin'):
                adb('push', from_dir / filename, f'{remote}/inputs/{key}/{filename}')

    def device_run(mode, inp, output, reps, warm, kind):
        out = shell(f'cd {remote}/{mode} && LD_LIBRARY_PATH=.. taskset f0 ../kokora {args.graph} '
                    f'{quote(inp)} {quote(output)} {reps} {warm} 4')
        (args.dest / f'{kind}-{mode}.jsonl').write_text(out + '\n', encoding='utf-8')
        parsed = [json.loads(line) for line in out.splitlines() if line.startswith('{')]
        rows = [r for r in parsed if r.get('iteration', -1) >= 0]
        return rows

    results = {'serial': args.serial, 'graph': args.graph, 'conditions': {}}
    all_cases = [cases[k] for k in to_run]
    for mode in MODES:
        host_dir = args.dest / mode
        host_dir.mkdir()
        jobs = host_dir / 'jobs.tsv'
        jobs.write_bytes(''.join(f'{remote}/inputs/{k}\t{remote}/{mode}/{k}.f32\n' for k in to_run).encode('utf-8'))
        adb('push', jobs, f'{remote}/{mode}/jobs.tsv')
        rows = device_run(mode, '@jobs.tsv', '-', 1, 0, 'quality')
        verify(rows, mode, args.graph, all_cases, len(all_cases))
        quality = {}
        for key in to_run:
            pcm = host_dir / f'{key}.f32'
            adb('pull', f'{remote}/{mode}/{key}.f32', pcm)
            reference = OLD / 'cpu' / f'{key}.f32' if args.graph == 'bucket' else ROOT / 'experiments/final65-abba/cpu.f32'
            ref = np.fromfile(reference, dtype='<f4').astype('float64')
            measured = np.fromfile(pcm, dtype='<f4').astype('float64')
            assert ref.size == measured.size == cases[key]['d'] * 600
            finite = bool(np.isfinite(measured).all())
            clipped = int(np.sum(np.abs(measured) > 1.0))
            relative = np.linalg.norm(measured - ref) / np.linalg.norm(ref)
            quality[key] = {'voice': cases[key]['voice'], 'samples': ref.size, 'finite': finite,
                            'snr_db': float(-20 * np.log10(relative)), 'clipped_samples': clipped}
        results['conditions'][mode] = {'logical_input_bytes': PORTS[mode][0], 'logical_output_bytes': PORTS[mode][1],
                                       'quality': quality, 'raw_ms': [], 'raw_sync_ms': []}
    for i, mode in enumerate(['fp32', 'fp16', 'fp16', 'fp32', 'fp16', 'fp32', 'fp32', 'fp16']):
        rows = device_run(mode, f'../inputs/{timed_case}', 'timed.f32', args.runs, 2, f'{i:02d}')
        verify(rows, mode, args.graph, [cases[timed_case]] * args.runs, args.runs)
        results['conditions'][mode]['raw_ms'].extend(r['ms'] for r in rows)
        results['conditions'][mode]['raw_sync_ms'].extend(r['npu_ms'] for r in rows)
        print(i, mode, np.median(results['conditions'][mode]['raw_ms']), flush=True)
    for mode, cond in results['conditions'].items():
        ms = cond['raw_ms']
        p50, p95 = [float(v) for v in np.percentile(ms, [50, 95])]
        seconds = cases[timed_case]['d'] / 40
        cond.update(n=len(ms), p50_ms=p50, p95_ms=p95, npu_p50_ms=float(np.median(cond['raw_sync_ms'])),
                    p50_rtf=p50 / (1000 * seconds), p50_acoustic_frames_s=cases[timed_case]['d'] * 1000 / p50)
    a, b = (results['conditions'][m] for m in ('fp32', 'fp16'))
    results['p50_gain_pct'] = 100 * (1 - b['p50_ms'] / a['p50_ms'])
    results['gates'] = {'quality': all(v['finite'] and v['snr_db'] >= 35 and v['clipped_samples'] == 0
                                      for v in b['quality'].values()),
                        'p50_gain_ge5_pct': results['p50_gain_pct'] >= 5, 'p95_no_regression': b['p95_ms'] <= a['p95_ms']}
    (args.dest / 'summary.json').write_text(json.dumps(results, indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
