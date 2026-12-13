"""Replay committed Android evidence. Never benchmark a host in CI."""
import json
import unittest
from pathlib import Path
from unittest.mock import Mock

import numpy as np

from hybrid.package_config import ARCHIVES, HALF_PORTS, port_shapes
from segmentation.benchmark import check_device, hot_times
from segmentation.manifest import PORTS
from tools.model_fetch import REV, REPO

ROOT = Path(__file__).resolve().parents[1]


def read(path):
    return json.loads((ROOT / path).read_text(encoding="utf-8"))


class Release(unittest.TestCase):
    def test_reference(self):
        for asset in read("models/kokoro-v1.0/sources.json"):
            self.assertTrue(asset["url"].startswith(REPO + "?"))
            if asset["file"] != "README.md":
                self.assertEqual(asset["revision"], REV)
        graph = read("baseline/graph.json")
        self.assertEqual(graph["nodes"], sum(graph["operators"].values()))
        self.assertEqual(graph["operator_types"], len(graph["operators"]))
        ref = read("baseline/fixture/reference.json")
        self.assertEqual(ref["sample_rate_hz"], 24000)
        self.assertEqual((ref["input_ids"][0], ref["input_ids"][-1]), (0, 0))
        self.assertEqual(ref["voice_row"], len(ref["input_ids"])-2)
        self.assertTrue(0 < ref["rms"] <= ref["peak"] <= 1)

    def test_compiled_buckets(self):
        for cap, folder in ARCHIVES.items():
            spec = read(f"vocoder/{folder}/reference.json")
            self.assertEqual((spec["runtime_input_shapes"], spec["shape_out"]),
                             port_shapes(cap, pcm=False))
            self.assertEqual(spec.get("runtime_dtype", "float32"),
                             "float16" if cap in HALF_PORTS else "float32")

    def test_release_holdout(self):
        cases = [r for r in read("quant/generator/corpus/manifest.json") if r["split"]=="test"]
        held = read("waveopt/release65/heldout.json")
        self.assertEqual(set(held), {c["id"] for c in cases})
        self.assertGreater(len({c["voice"] for c in cases}), 1)
        rows = [json.loads(line) for line in (ROOT/"waveopt/release65/phone.jsonl").read_text().splitlines()]
        for i, case in enumerate(cases):
            row, = (r for r in rows if r.get("job")==i)
            result = held[case["id"]]
            self.assertEqual((row["input_bytes"], row["output_bytes"]), PORTS[65])
            self.assertEqual((row["npu_runs"], row["samples"]), (1, case["d"]*600))
            self.assertEqual(result["samples"], row["samples"])
            self.assertEqual(result["voice"], case["voice"])
            self.assertTrue(np.isfinite(result["snr_db"]) and result["snr_db"] >= 35)

    def test_device_binding(self):
        check_device(Mock(side_effect=["phone", "mt6897", ""]), "phone")
        for replies in (["other"], ["phone", "other"], ["phone", "mt6897", "1"]):
            with self.assertRaises(ValueError):
                check_device(Mock(side_effect=replies), "phone")

    def test_abba(self):
        folder = ROOT / "experiments/smart-cpu-abba"
        summary = read(folder / "summary.json")
        hello = read("baseline/fixture/reference.json")["phonemes"]
        long = read("vocoder/bucket200-fold-fp16io/long/fixture.json")["phonemes"]
        inputs = {
            "d26": read("vocoder/bucket-fold/hi/lite_quality.json")["phonemes"],
            "d65": hello,
            "d92": hello + " " + read("encoder/second/fixture.json")["phonemes"],
            "d146": long,
            "split": long + " " + long,
        }
        self.assertEqual(set(summary), set(inputs))
        for job, (label, text) in enumerate(inputs.items()):
            case = summary[label]
            totals = {"cpu": [], "smart": []}
            for i, mode in enumerate(("cpu","smart","smart","cpu")):
                rows = [json.loads(s) for s in (folder/f"{i}-{mode}.jsonl").read_text().splitlines()]
                self.assertGreater(rows[0]["init_ms"], 0)
                totals[mode].extend(hot_times(rows, job, mode, label, text))
                for r in rows:
                    if r.get("job")==job and r["iteration"]>=0:
                        self.assertEqual(r["samples"], case[mode]["samples"])
            for mode, values in totals.items():
                stats = case[mode]
                self.assertEqual(stats["n"], len(values))
                self.assertAlmostEqual(stats["p50_ms"], np.median(values))
                self.assertAlmostEqual(stats["p95_ms"], np.percentile(values,95))
                self.assertAlmostEqual(stats["rtf"], stats["p50_ms"]*24/stats["samples"])
            self.assertAlmostEqual(case["speedup"], case["cpu"]["p50_ms"]/case["smart"]["p50_ms"])
            self.assertGreater(case["speedup"], 1)
            if label=="split":
                self.assertNotIn("snr_db", case)
            else:
                self.assertEqual(case["cpu"]["samples"], case["smart"]["samples"])
                self.assertGreaterEqual(case["snr_db"], 35)

    def test_rejects_bad_hot_runs(self):
        rows = [dict(job=0, iteration=i, ms=1, npu_runs=0) for i in range(3)]
        for change in (dict(iteration=1), dict(ms=float("nan")), dict(npu_runs=1)):
            with self.assertRaises(ValueError):
                hot_times([*rows[:2], dict(rows[-1], **change)], 0, "cpu", "d26", "hˈaɪ.")
