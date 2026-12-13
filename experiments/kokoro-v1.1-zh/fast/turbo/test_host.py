"""Boundary checks for the lab harness. These contain no PC speed benchmarks."""
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np

import cooling
import qualify
from report import minimum, verify
from measure import DOZEN, NARRATION, paced_run, validate
from install import models, options
from playback import analyze, check_prefix
from selection import bank
from stream_audit import schedule
from long800.transcribe import spans


class Contracts(unittest.TestCase):
    def test_final_run_matches_android_logs(self):
        root = qualify.ROOT
        summary = qualify.read(root/"checks.json")
        self.assertEqual(qualify.installed(), summary["archives"])
        self.assertEqual(summary["archives"]["total"], 24)
        cases = qualify.read(root/"paired/results.json")
        self.assertEqual(len(cases), 9)
        requests = 0
        for name, case in cases.items():
            self.assertEqual(set(case["summary"]), {"base", "current", "turbo"})
            for arm, stats in case["summary"].items():
                quality = case["quality"][arm]
                blocks = verify(root/"paired", name, arm, stats, quality)
                self.assertEqual([len(block) for block in blocks], [3] * 6)
                requests += sum(map(len, blocks))
                self.assertEqual(quality["npu_pcm_full_scale_samples"], 0)
                self.assertGreaterEqual(minimum(quality), 35)
        self.assertEqual(requests, 486)
        log = (root/"banks/voices.requests.jsonl").read_text(encoding="utf-8")
        rows = [json.loads(line) for line in log.splitlines()]
        self.assertEqual(len(rows), 200)
        self.assertTrue(all(row["pcm16_equal"] for row in rows))
        self.assertCountEqual((row["case"] for row in rows),
                              (f"{voice}-{kind}" for voice in qualify.accepted() for kind in ("d200", "long")))
        for group, folder, count in (("paired", "paired", requests), ("voices", "banks", 1+len(rows))):
            observed = qualify.admissions(root/folder, count)
            self.assertEqual(json.loads(json.dumps(observed)), summary[group]["thermal"])

    def test_release_defaults_are_explicit(self):
        legacy=options(["--assemble"])
        plus=options(["--plus","--assemble"])
        self.assertEqual((legacy.package.name,legacy.tail.name,legacy.all_voices),("release1","balanced",False))
        self.assertEqual((plus.package.name,plus.tail.name,plus.all_voices),("release2","plus",True))
        self.assertEqual(options(["--plus","--binary","runner"]).binary,Path("runner"))

    def test_quick_start_suffix_is_exact(self):
        original=np.zeros(24000,"<i2")
        original[7200]=33
        data=original.tobytes()
        row=dict(parts=[dict(frames=40)],skipped_samples=5280)
        self.assertEqual(check_prefix(data,original[5280:].tobytes(),row,True),5280)
        with self.assertRaises(ValueError):
            check_prefix(data,original[5400:].tobytes(),row,True)
        with self.assertRaises(ValueError):
            check_prefix(data,data,row,False)

    def test_bench_repeats_are_explicitly_admitted(self):
        with TemporaryDirectory() as tmp:
            # Protocol only: no host inference, no timers.
            # adb shell -T forwards the raw bytes to Android std::getline.
            program=(r'import sys;print("done");print("#next",flush=True);'
                     r'assert sys.stdin.buffer.readline()==b"go\n";print("done")')
            device=SimpleNamespace(adb=[sys.executable,"-c",program],out=Path(tmp))
            gates=[]
            log=paced_run(device,"ignored","steps",2,lambda:gates.append(1))
            self.assertEqual(log.splitlines(),["done","#next","done"])
            self.assertEqual(gates,[1])
            device.adb[-1]='print("no gate")'
            with self.assertRaises(RuntimeError):
                paced_run(device,"ignored","old",2,lambda:None)

    def test_readback_uses_the_matching_limit(self):
        def one(frames,**policy):
            row=dict(parts=[dict(begin=0,end=4,frames=frames)],samples=600*frames)
            return list(spans(row,**policy))
        self.assertEqual(one(200),[(0,1,0,120000)])
        self.assertEqual(one(240,narrate=True),[(0,1,0,144000)])
        with self.assertRaises(ValueError):
            one(201)
        with self.assertRaises(ValueError):
            one(241,narrate=True)

    def test_thermal_admission(self):
        log="""Thermal Status: 2
Cached temperatures:
Temperature{mValue=96.134, mType=0, mName=CPU, mStatus=4}
Temperature{mValue=56.62, mType=3, mName=SKIN, mStatus=3}
Current temperatures from HAL:
Temperature{mValue=58.211, mType=0, mName=CPU, mStatus=0}
Temperature{mValue=36.565, mType=3, mName=SKIN, mStatus=0}
Temperature{mValue=53.859, mType=9, mName=NPU, mStatus=0}
Temperature{mValue=53.859, mType=13, mName=SOC, mStatus=0}
"""
        row=cooling.parse(log)
        self.assertEqual(row,dict(cpu_c=58.211,skin_c=36.565,npu_c=53.859,soc_c=53.859,status=0,service=2))
        self.assertTrue(cooling.ready(row,cooling=True))
        for change in (dict(service=3),dict(cpu_c=76),dict(skin_c=42),dict(npu_c=85),
                       dict(soc_c=82,service=0),dict(status=1),dict(status=4,service=0)):
            self.assertFalse(cooling.ready(dict(row,**change)))
        self.assertFalse(cooling.ready(dict(row,cpu_c=78,skin_c=43,service=0),cooling=True))
        self.assertTrue(cooling.ready(dict(row,cpu_c=65,skin_c=41,status=1,service=1),cooling=True))
        with self.assertRaises(RuntimeError):
            cooling.parse(log.split("Current temperatures")[0])

    def test_exact_is_never_a_padding_bucket(self):
        def check(d,name,caps):
            ref=[[0,4,d]]
            row=dict(parts=[dict(begin=0,end=4,frames=d,archive=name,run_ms=1)],samples=600*d)
            validate(row,ref,caps,range(31,41))
        for d,leaf in ((30,"generator_32"),(31,"full_31"),(32,"full_32"),(40,"full_40"),(41,"generator_48")):
            check(d,leaf+".dla",DOZEN)
        check(201,"generator_216.dla",NARRATION)
        check(240,"generator_240.dla",NARRATION)
        for d,leaf in ((30,"full_31"),(36,"generator_48"),(201,"generator_216")):
            with self.assertRaises(ValueError):
                check(d,leaf+".dla",DOZEN)

    def test_six_seconds_is_an_explicit_package(self):
        self.assertNotIn("narrate.onnx",models(DOZEN,[]))
        files=models(NARRATION,[31,32])
        for name in ("narrate.onnx","full_32.dla","generator_32.dla","generator_240.dla"):
            self.assertIn(name,files)
        for caps,exact in ((DOZEN,[32,32]),(DOZEN,[241]),((*DOZEN,240),[])):
            with self.assertRaises(ValueError):
                models(caps,exact)
        with self.assertRaises(ValueError):
            bank("../../other")

    def test_consumer_requires_a_complete_prefix(self):
        data=np.full(1200,1000,"<i2").tobytes()
        parts=[dict(frames=1),dict(frames=1)]
        stats=analyze([[1200,10000],[2400,42000]],data,parts)
        self.assertEqual(stats["minimum_initial_wait_ms"],7.)
        with self.assertRaises(ValueError):
            analyze([[1200,10000]],data,parts)

    def test_schedule_checks_last_byte_and_retains_negative_margins(self):
        rows=[dict(i=i,first_ms=2,main_first_ms=a,main_last_ms=b,samples=600,
                   parts=[dict(frames=1)]) for i,(a,b) in enumerate([(300,301),(320,322),(349,357)])]
        audit=schedule(rows)
        self.assertEqual(audit["subsequent_full_clause_margins_ms"],[3,-7])
        self.assertEqual(audit["worst_clause"],3)
        with self.assertRaises(ValueError):
            schedule(rows[::2])
        rows[2]["samples"]-=1
        with self.assertRaises(ValueError):
            schedule(rows)


if __name__=="__main__":
    unittest.main()
