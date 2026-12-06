import unittest

from compare import check_texts


class PairedScoring(unittest.TestCase):
    def test_counts_lexical_difference_even_if_raw_text_differs_in_case(self):
        self.assertEqual(check_texts("librispeech-test-clean", ["How are you?"] * 4, "HOW ARE YOU"),
                         (False, True, "How are you?"))
        self.assertEqual(check_texts("librispeech-test-clean", ["How were you?"] * 4, "HOW ARE YOU"),
                         (True, True, "How were you?"))

    def test_does_not_silently_discard_nonrepeatable_utterances(self):
        with self.assertRaises(ValueError):
            check_texts("aishell1-test", ["甲", "甲", "乙", "甲"], "甲")
        with self.assertRaises(ValueError):
            check_texts("aishell1-test", ["甲"], "甲")


if __name__ == "__main__":
    unittest.main()
