import json
import runpy
import subprocess
import sys
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def example(frames):
    parts = []
    n_in = n_out = 0
    # Independent oracle from the deployed archives, not the implementation.
    ports = {32: (487524, 338008), 65: (989652, 156000),
             128: (1948260, 1351768), 200: (1521906, 1056044)}
    for i, d in enumerate(frames):
        cap = next(k for k in ports if d <= k)
        size_in, size_out = ports[cap]
        n_in += size_in
        n_out += size_out
        parts.append(dict(begin=i, end=i+1, frames=d, phonemes="ə", head_trim=0, tail_trim=0))
    return dict(segments=parts, npu_runs=len(parts), duration_only_runs=(len(parts)+509)//510 if len(parts)>1 else 0,
                samples=600*sum(frames), input_bytes=n_in, output_bytes=n_out)


class Smart(unittest.TestCase):
    def setUp(self):
        from segmentation.manifest import validate
        self.validate = validate

    def test_01_device(self):
        from segmentation.verify import examples
        cases = examples(ROOT)
        self.assertEqual(len(cases), 5)
        for _, folder, _, text in cases:
            row = json.loads((folder/"segments.json").read_text(encoding="utf-8"))
            caps = [next(c for c in (32,65,128,200) if c >= s["frames"]) for s in row["segments"]]
            self.assertEqual(self.validate(row, text), caps)

    def test_02_routing(self):
        for d in range(1, 201):
            self.assertEqual(self.validate(example([d]), "ə"), [next(c for c in (32,65,128,200) if c >= d)])

    def test_03_stress(self):
        frames = [1,32,33,65,66,128,129,200]*512
        row = example(frames)
        before = deepcopy(row)
        self.assertEqual(self.validate(row, "ə"*len(frames)), [32,32,65,65,128,128,200,200]*512)
        self.assertEqual(row, before)

    def invalid(self, row, text="əə"):
        with self.assertRaises(ValueError):
            self.validate(row, text)

    def bad(self, index=None, **fields):
        row = example([65, 66])
        target = row if index is None else row["segments"][index]
        target.update(fields)
        self.invalid(row)

    def test_04_domain(self):
        self.invalid(example([]), "")
        for d in (-1, 0, 201, 240):
            row = example([200])
            row["segments"][0]["frames"] = d
            row["samples"] = 600*d
            self.invalid(row, "ə")
        self.invalid({})
        self.bad(segments=None)

    def test_05_types(self):
        for k,v in (("begin",False),("end",1.0),("frames",65.0),("head_trim",False)):
            self.bad(0, **{k:v})
        for k,v in (("npu_runs",2.0), ("duration_only_runs",True), ("samples",78600.0)):
            self.bad(**{k:v})
        row = example([1])
        row["segments"][0]["frames"] = True
        self.invalid(row, "ə")

    def test_06_spans(self):
        self.bad(1, begin=0)
        self.bad(0, end=0)
        self.bad(1, end=3)
        self.bad(1, phonemes="e")
        self.invalid(example([65,66]), "əəə")
        row = example([65,66])
        row["segments"][1].update(end=1, phonemes="")
        self.invalid(row, "ə")

    def test_07_samples(self):
        self.bad(1, head_trim=1)
        self.bad(0, tail_trim=1)
        self.bad(samples=78599)

    def test_08_runs(self):
        self.bad(npu_runs=4)
        self.bad(duration_only_runs=-1)
        self.bad(duration_only_runs=2)
        row = example([65,66])
        del row["duration_only_runs"]
        self.invalid(row)

    def test_09_inputs(self):
        for d in (32, 65, 128, 200):
            row = example([d])
            row["input_bytes"] += 1
            self.invalid(row, "ə")
            del row["input_bytes"]
            self.invalid(row, "ə")

    def test_10_outputs(self):
        for d in (32, 65, 128, 200):
            row = example([d])
            row["output_bytes"] *= 2
            self.invalid(row, "ə")
            del row["output_bytes"]
            self.invalid(row, "ə")

    def test_policy_comes_from_packer(self):
        # Move PCM and half-width ports to an added bucket in a fresh interpreter.
        code = """
import json, sys
sys.path.insert(0, sys.argv[1])
from hybrid import package_config as config
config.ARCHIVES[48] = "trial"
config.SMART_PCM = {48:"trial.dla"}
config.HALF_PORTS = {48}
from segmentation.manifest import validate
row = json.loads(sys.argv[2])
if validate(row, 'ə') != [48]:
    raise ValueError("Did not switch to the new packet layout")
"""
        row = example([45])
        row.update(input_bytes=2*(512*96 + 22*5761 + 128 + 6723), output_bytes=2*600*48)
        subprocess.run([sys.executable, "-I", "-X", "utf8", "-c", code, str(ROOT), json.dumps(row)],
                       check=True)

    def test_no_split_inside_diphthong(self):
        row = example([65, 66])
        for part, symbol in zip(row["segments"], "aɪ"):
            part["phonemes"] = symbol
        self.invalid(row, "aɪ")
