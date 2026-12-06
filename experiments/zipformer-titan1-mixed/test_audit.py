import unittest

from audit import compare_text


class AccuracyGate(unittest.TestCase):
    def test_spacing_is_not_a_quality_failure(self):
        self.assertTrue(compare_text("librispeech-test-clean", " WE are ready.", "we are ready")["same"])
        self.assertTrue(compare_text("mixed", "我们 test，today", "我 们 TEST today.")["same"])

    def test_same_error_totals_do_not_hide_different_words(self):
        metric = compare_text("librispeech-test-other", "leave coat", "leave goat")
        self.assertFalse(metric["same"])
        self.assertEqual(metric["distance"], 1)

    def test_first_difference_keeps_real_substitutions(self):
        self.assertFalse(compare_text("mixed", "我喜欢cat", "我喜欢cap")["same"])


if __name__ == "__main__":
    unittest.main()
