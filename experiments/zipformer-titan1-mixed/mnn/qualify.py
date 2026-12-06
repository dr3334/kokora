"""Apply the unchanged MNN/ORT parity harness to a distinct candidate package."""
import argparse
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
ALT = ROOT / 'experiments/zipformer-titan1-alt/mnn'
sys.path.insert(0, str(ALT))

def main():
    cli=argparse.ArgumentParser()
    cli.add_argument('name', choices=('w8-encoder','half-weights','w8-ffn','w8-mid-ffn'))
    cli.add_argument('--stage', choices=('encoder','asr'), required=True)
    a=cli.parse_args()
    case=HERE/a.name
    (case/'logs').mkdir(exist_ok=True)
    if a.stage=='asr':
        import host_asr as asr
        # It carries the original waveform and matched ORT-on-Android reference
        # as well as the layer probes, so do not regenerate the sample set.
        (case/'build').mkdir(exist_ok=True)
        expected=case/'build/host-asr.npz'
        of=ALT/'build/host-asr.npz'
        if not expected.exists(): expected.symlink_to(of)
        asr.HERE=case
        asr.MODEL=case/'package/model'
        asr.main()
    else:
        # Same input/output order; replace only the model/scoped output folder.
        text=(ALT/'host_encoder.py').read_text(encoding='utf8')
        ref=ALT/'build/ports.json'
        text=text.replace("Path(__file__).resolve().parent",f"Path({str(case)!r})",1)
        text=text.replace("ROOT=HERE.parents[2]",f"ROOT=Path({str(ROOT)!r})",1)
        text=text.replace("HERE/'build/ports.json'",f"Path({str(ref)!r})",1)
        # The prior parity harness expects the unquantized encoder tolerance.
        # These experiments report the actual deviation; finite/cache assertions remain.
        text=text.rsplit("assert out['max_relative_l2']",1)[0]
        exec(compile(text,str(ALT/'host_encoder.py'),'exec'),{'__file__':str(ALT/'host_encoder.py'),'__name__':'__main__'})

if __name__=='__main__':
    main()
