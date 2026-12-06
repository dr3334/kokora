"""Verify the deployed NCNN FP16 scope, precision boundaries, and fixed graph ABI."""

from pathlib import Path
import sys
import unittest


HERE = Path(__file__).resolve().parent
UPSTREAM = HERE.parents[1] / "zipformer-titan1-alt" / "ncnn" / "package" / "model"
ENCODER = "encoder_jit_trace-pnnx.ncnn.param"
CONV130 = '--conv130' in sys.argv
if CONV130:
    sys.argv.remove('--conv130')
SELECTED = {"conv_130"} if CONV130 else {"conv_128", "conv_129", "conv_130"}


class CandidateTest(unittest.TestCase):
    def test_only_selected_convolutions_have_half_precision(self):
        result = HERE / ("package-conv130" if CONV130 else "package") / "model" / ENCODER
        self.assertTrue(result.is_file(), "prepare the isolated mixed candidate")
        source = (UPSTREAM / ENCODER).read_text().splitlines()
        candidate = result.read_text().splitlines()
        self.assertEqual(candidate[0], source[0])
        self.assertEqual([int(n) for n in candidate[1].split()], [int(n) + len(SELECTED) for n in source[1].split()])
        original = [line.split() for line in source[2:]]
        actual = [line.split() for line in candidate[2:]]
        self.assertEqual({x[1] for x in actual if "31=96" in x}, SELECTED)
        index = 0
        for layer in original:
            row = actual[index]
            self.assertEqual(row[:4], layer[:4])
            if layer[1] in SELECTED:
                self.assertEqual(row[4], layer[4])
                self.assertEqual(row[5], f"mix_half_{layer[1]}")
                self.assertEqual(row[6:], [*layer[6:], "31=96"])
                cast = actual[index + 1]
                self.assertEqual(cast, ["Cast", f"mix_cast_{layer[1]}", "1", "1", row[5], layer[5],
                                        "0=2", "1=1", "31=3"])
                index += 1
            else:
                self.assertEqual(row, [*layer, "31=3"])
            index += 1
        self.assertEqual(index, len(actual))
        self.assertEqual(len([row for row in actual if row[0] == "Input"]), 36)
        for f in UPSTREAM.iterdir():
            if f.name != ENCODER:
                self.assertTrue(f.samefile(result.parent / f.name), f"Reuse {f.name} as a read-only fixture")


if __name__ == "__main__":
    unittest.main()
