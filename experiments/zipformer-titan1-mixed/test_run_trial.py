import unittest

from run_trial import trial_command


class TrialCommandTest(unittest.TestCase):
    def test_timing_uses_selected_encoder_memory_without_profiler(self):
        cmd = trial_command("/data/local/tmp/run", "mixed-precision/trial.list", 2, "low")
        self.assertIn("KOKORA_ENCODER_MEMORY=low taskset 80", cmd)
        self.assertTrue(cmd.endswith("mixed-precision/trial.list 1 1 2"))
        self.assertNotIn("simpleperf", cmd)

    def test_separate_perf_run_wraps_same_affinity_and_runner(self):
        cmd = trial_command("/data/local/tmp/run", "fast.list", 0, "normal", "/data/local/tmp/run/profile.data")
        self.assertIn("KOKORA_ENCODER_MEMORY=normal simpleperf record -e task-clock", cmd)
        self.assertIn("-o /data/local/tmp/run/profile.data -- taskset 80", cmd)
        self.assertTrue(cmd.endswith("fast.list 1 1 0"))

    def test_old_benchmark_command_does_not_set_new_environment(self):
        cmd = trial_command("/data/local/tmp/run", "mixed-precision/trial.list", 2)
        self.assertIn("/lib taskset 80", cmd)
        self.assertNotIn("KOKORA_ENCODER_MEMORY", cmd)
