from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from build_np7 import compiler_command
from run_np7 import validate_audio


def event(archive="generator_65.dla"):
    return {
        "samples": 19800,
        "npu_runs": 1,
        "segments": [{"begin": 0, "end": 5, "frames": 33}],
        "neuron": [{"archive": archive}],
    }


class QuickstartTests(unittest.TestCase):
    def test_wsl_paths_are_arguments_not_shell_fragments(self):
        cmd = compiler_command("Ubuntu-22.04", "/mnt/c/my repo", "/mnt/d/NP7 SDK/host",
                               "experiments/a.tflite", "experiments/a.dla")
        self.assertEqual(cmd, [
            "wsl", "-d", "Ubuntu-22.04", "--", "env", "NEURON_SDK_HOST=/mnt/d/NP7 SDK/host",
            "bash", "/mnt/c/my repo/device/compile_dla.sh", "/mnt/c/my repo/experiments/a.tflite",
            "/mnt/c/my repo/experiments/a.dla", "--relax-fp32",
        ])

    def test_confirmed_npu_route_accepts_complete_audio(self):
        src = np.zeros(19800, dtype="<f4")
        parts, archives = validate_audio(event(), src, symbol_count=5)
        self.assertEqual((parts, archives), ([[0, 5, 33]], ["generator_65.dla"]))

    def test_onnx_cpu_fallback_is_not_npu_success(self):
        row = dict(event(), npu_runs=0, neuron=[])
        with self.assertRaisesRegex(RuntimeError, "NPU"):
            validate_audio(row, np.zeros(19800, dtype="<f4"), symbol_count=5)

    def test_truncated_and_nonfinite_audio_fail(self):
        with self.assertRaisesRegex(RuntimeError, "samples"):
            validate_audio(event(), np.zeros(19799, dtype="<f4"), symbol_count=5)
        src = np.zeros(19800, dtype="<f4")
        src[0] = np.nan
        with self.assertRaisesRegex(RuntimeError, "finite"):
            validate_audio(event(), src, symbol_count=5)


if __name__ == "__main__":
    unittest.main()
