
import unittest

from src.recognition.evaluation import (
    normalize_text,
    calculate_cer,
    calculate_wer,
    exact_match,
    levenshtein_distance
)


class TestEvaluation(unittest.TestCase):

    def test_normalization(self):
        self.assertEqual(
            normalize_text("  T.   Oxetol  "),
            "t. oxetol"
        )

    def test_identical_text(self):
        self.assertEqual(calculate_cer("hello", "hello"), 0.0)
        self.assertEqual(calculate_wer("hello world", "hello world"), 0.0)

    def test_character_error(self):
        self.assertAlmostEqual(
            calculate_cer("cat", "bat"),
            1 / 3
        )

    def test_word_error(self):
        self.assertAlmostEqual(
            calculate_wer("hello world", "hello there"),
            1 / 2
        )

    def test_exact_match(self):
        self.assertTrue(exact_match("T. Oxetol", "t. oxetol"))
        self.assertFalse(exact_match("T. Oxetol", "Oxetol"))

    def test_levenshtein_distance(self):
        self.assertEqual(
            levenshtein_distance("kitten", "sitting"),
            3
        )


if __name__ == "__main__":
    unittest.main()
