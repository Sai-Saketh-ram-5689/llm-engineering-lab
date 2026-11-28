
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

sys.path.insert(0, str(ROOT / "evaluation"))

from scorer import (
    normalize,
    parse_number,
    extract_choice,
    score_response,
)


class TestNormalization(unittest.TestCase):

    def test_case_normalization(self):
        self.assertEqual(normalize("TOKYO"), "tokyo")

    def test_punctuation(self):
        self.assertEqual(normalize("Tokyo."), "tokyo")

    def test_whitespace(self):
        self.assertEqual(
            normalize(" machine   learning "),
            "machine learning",
        )


class TestNumericScoring(unittest.TestCase):

    def test_integer(self):
        self.assertEqual(parse_number("30"), 30)

    def test_decimal(self):
        self.assertEqual(parse_number("30.0"), 30)

    def test_scientific_notation(self):
        self.assertEqual(
            parse_number("1e9"),
            1000000000,
        )

    def test_comma_separator(self):
        self.assertEqual(
            parse_number("1,000,000,000"),
            1000000000,
        )

    def test_invalid_number(self):
        self.assertIsNone(parse_number("30 and 40"))

    def test_explanation_rejected(self):
        self.assertIsNone(
            parse_number("The answer is 30")
        )


class TestChoiceScoring(unittest.TestCase):

    def test_valid_choice(self):
        self.assertEqual(extract_choice("B"), "B")

    def test_lowercase_choice(self):
        self.assertEqual(extract_choice("b"), "B")

    def test_answer_prefix(self):
        self.assertEqual(
            extract_choice("Answer: B"),
            "B",
        )

    def test_multiple_choices(self):
        self.assertIsNone(extract_choice("B or C"))

    def test_strict_format(self):
        self.assertIsNone(
            extract_choice("C. Quantization")
        )


class TestResponseScoring(unittest.TestCase):

    def test_correct_exact(self):
        result = score_response(
            "Tokyo.",
            "Tokyo",
            "exact",
        )
        self.assertTrue(result["correct"])

    def test_incorrect_exact(self):
        result = score_response(
            "Osaka",
            "Tokyo",
            "exact",
        )
        self.assertFalse(result["correct"])

    def test_case_sensitive(self):
        result = score_response(
            "hello",
            "HELLO",
            "case_sensitive",
        )
        self.assertFalse(result["correct"])

    def test_leading_zeros(self):
        result = score_response(
            "007",
            "007",
            "case_sensitive",
        )
        self.assertTrue(result["correct"])

    def test_missing_leading_zeros(self):
        result = score_response(
            "7",
            "007",
            "case_sensitive",
        )
        self.assertFalse(result["correct"])

    def test_unknown_method(self):
        with self.assertRaises(ValueError):
            score_response("A", "A", "unknown")


if __name__ == "__main__":
    unittest.main()
