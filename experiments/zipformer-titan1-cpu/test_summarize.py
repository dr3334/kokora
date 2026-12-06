import unittest

from summarize import score, validate_block


class Scoring(unittest.TestCase):
    def test_word_and_han_normalization_keep_unexpected_language_as_error(self):
        self.assertEqual(score("librispeech-test-clean", "Don't stop!", "don’t stop 好"), (1, 2))
        self.assertEqual(score("aishell1-test", "你 好。", "你们好"), (1, 2))
        self.assertEqual(score("mixed", "请说 Hello world", "请说 hello"), (1, 4))

    def test_rejects_omitted_or_duplicated_audio(self):
        row = {"wav": "a.wav", "samples": 16000, "ms": 40, "decode_ms": 38,
               "steps": 3, "text": "test"}
        validate_block([row], {"a.wav": 16000})
        for rows, durations in (([], {"a.wav": 16000}), ([row, row], {"a.wav": 16000}),
                                ([row], {"a.wav": 16001})):
            with self.assertRaises(ValueError):
                validate_block(rows, durations)


if __name__ == "__main__":
    unittest.main()
