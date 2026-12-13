"""The tutorial is checked against the archived Android results, not PC timings."""
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"tutorial"))
import lesson
import probe
from reproduce import CAPS, EXACT, workspace

class Tutorial(unittest.TestCase):
    def test_new_run_cannot_escape(self):
        for bad in (".", "..", "a/b", "x:y", r"..\old", ".tools", "x "):
            with self.assertRaises(ValueError):
                workspace(bad)
        self.assertEqual(workspace("lab").parent.name,".repro")

    def test_lesson_uses_hot_samples(self):
        output=StringIO()
        with redirect_stdout(output):
            lesson.replay()
        self.assertIn("2.544×",output.getvalue())
        self.assertIn("1.994×",output.getvalue())

    def test_selector_boundaries(self):
        self.assertEqual(len({lesson.predict(d) for d in range(1,241)}),len(CAPS)+len(EXACT))
        for d,plan in [(30,"generator_32"),(31,"full_31"),(40,"full_40"),
                       (41,"generator_48"),(64,"generator_65"),(201,"generator_216"),(240,"generator_240")]:
            self.assertEqual(lesson.predict(d),plan+".dla")
        for d in (0,241):
            with self.assertRaises(ValueError):
                lesson.predict(d)

    def test_invisible_is_unknown(self):
        answer=probe.probe(lambda cmd: "mt6897" if cmd=="getprop ro.board.platform" else None)
        self.assertIsNone(answer["mvpu_driver"])
        self.assertIsNone(answer["libneuron_runtime.7.so"])

    def test_plan_is_not_a_core_count(self):
        log=" ├ Target: MDLA_5_0\nTargetExecutionOrder:\n ├ EDPA_1_0\n ├ EDPA_1_0\n └ MDLA_5_0\n"
        self.assertEqual(probe.plan(log.encode()),{
            "compiler_targets":["MDLA_5_0"],"plan_entries":{"EDPA_1_0":2,"MDLA_5_0":1}})
        with self.assertRaises(ValueError):
            probe.plan(b"Target: MDLA_5_0")
