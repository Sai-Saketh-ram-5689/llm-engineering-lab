"""The reference's random fallbacks, and this port's refusal to guess them.

The two synthetic disagreements in the overnight run of 2026-12-23 (and a third found while fixing them)
had one cause: the comparison suite passed arguments outside the reference's domain, and the reference
substitutes a *random* value for those before checking -- a random letter for ``letter=" Z "``, a random
paragraph number for ``nth_paragraph=3`` when ``num_paragraphs=2``. Its verdict there is not reproducible,
so it is not an agreement case. This port declines such kwargs and says why.

``REQUIRED_KWARGS`` is asserted against the vendored reference, so a future reference update that adds or
renames an argument fails here rather than silently going unvalidated.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

from llmlab.evals import ifeval

THIRD_PARTY = Path(__file__).resolve().parents[1] / "third_party"


class ValidLetterTest(unittest.TestCase):
    def test_single_az_letters_are_valid(self):
        for letter in ("a", "z", "A", "Z", "m"):
            self.assertTrue(ifeval.valid_letter(letter), letter)

    def test_everything_else_is_invalid(self):
        for letter in ("", " Z ", "zz", "#", "!", "1", " ", None, 5, "é"):
            self.assertFalse(ifeval.valid_letter(letter), repr(letter))

    def test_padded_letter_is_not_stripped_into_validity(self):
        # The reference only strips a letter it has already accepted, so " Z " must not become "z".
        reason = ifeval.validate_kwargs("keywords:letter_frequency",
                                        {"letter": " Z ", "let_relation": "at least", "let_frequency": 2})
        self.assertIsNotNone(reason)
        self.assertIn("random letter", reason)

    def test_checker_raises_rather_than_guessing(self):
        with self.assertRaises(ifeval.UnscorableKwargs):
            ifeval.keywords_letter_frequency("Zebra zoo", {"letter": " Z ", "let_relation": "at least",
                                                           "let_frequency": 2})

    def test_valid_letter_is_scored_case_insensitively(self):
        for letter in ("z", "Z"):
            kw = {"letter": letter, "let_relation": "at least", "let_frequency": 2}
            self.assertIsNone(ifeval.validate_kwargs("keywords:letter_frequency", kw))
            self.assertTrue(ifeval.keywords_letter_frequency("Zebra zoo", kw))
            self.assertFalse(ifeval.keywords_letter_frequency("one z", kw))


class ValidateKwargsTest(unittest.TestCase):
    def test_absent_argument_is_declined(self):
        self.assertIn("at random when it is absent",
                      ifeval.validate_kwargs("startend:end_checker", {}))
        self.assertIn("at random when it is absent",
                      ifeval.validate_kwargs("language:response_language", {}))

    def test_empty_keyword_list_is_declined(self):
        self.assertIn("at random when it is empty",
                      ifeval.validate_kwargs("keywords:existence", {"keywords": []}))
        self.assertIn("at random when it is empty",
                      ifeval.validate_kwargs("keywords:frequency",
                                             {"keyword": "", "relation": "at least", "frequency": 1}))

    def test_negative_count_is_declined(self):
        self.assertIn("at random when it is negative",
                      ifeval.validate_kwargs("length_constraints:number_words",
                                             {"num_words": -1, "relation": "at least"}))

    def test_capital_frequency_is_not_redrawn_when_negative(self):
        # The reference redraws capital_frequency only when it is None, never for a negative value.
        self.assertIsNone(ifeval.validate_kwargs("change_case:capital_word_frequency",
                                                 {"capital_frequency": -1, "capital_relation": "at least"}))

    def test_nth_paragraph_outside_the_range_is_declined(self):
        reason = ifeval.validate_kwargs("length_constraints:nth_paragraph_first_word",
                                        {"num_paragraphs": 2, "nth_paragraph": 3, "first_word": "b"})
        self.assertIsNotNone(reason)
        self.assertIn("outside 1..num_paragraphs=2", reason)
        self.assertIsNotNone(ifeval.validate_kwargs("length_constraints:nth_paragraph_first_word",
                                                    {"num_paragraphs": 2, "nth_paragraph": 0, "first_word": "b"}))
        self.assertIsNone(ifeval.validate_kwargs("length_constraints:nth_paragraph_first_word",
                                                 {"num_paragraphs": 2, "nth_paragraph": 2, "first_word": "b"}))

    def test_valid_kwargs_are_accepted_for_every_instruction_type(self):
        valid = {
            "keywords:existence": {"keywords": ["a"]},
            "keywords:frequency": {"keyword": "a", "relation": "at least", "frequency": 1},
            "keywords:forbidden_words": {"forbidden_words": ["a"]},
            "keywords:letter_frequency": {"letter": "a", "let_relation": "at least", "let_frequency": 1},
            "language:response_language": {"language": "en"},
            "length_constraints:number_sentences": {"num_sentences": 1, "relation": "at least"},
            "length_constraints:number_paragraphs": {"num_paragraphs": 1},
            "length_constraints:number_words": {"num_words": 1, "relation": "at least"},
            "length_constraints:nth_paragraph_first_word": {"num_paragraphs": 1, "nth_paragraph": 1,
                                                            "first_word": "a"},
            "detectable_content:number_placeholders": {"num_placeholders": 1},
            "detectable_content:postscript": {"postscript_marker": "P.S."},
            "detectable_format:number_bullet_lists": {"num_bullets": 1},
            "detectable_format:constrained_response": {},
            "detectable_format:number_highlighted_sections": {"num_highlights": 1},
            "detectable_format:multiple_sections": {"section_spliter": "Section", "num_sections": 1},
            "detectable_format:json_format": {},
            "detectable_format:title": {},
            "combination:two_responses": {},
            "combination:repeat_prompt": {"prompt_to_repeat": "x"},
            "startend:end_checker": {"end_phrase": "x"},
            "startend:quotation": {},
            "change_case:capital_word_frequency": {"capital_frequency": 1, "capital_relation": "at least"},
            "change_case:english_capital": {},
            "change_case:english_lowercase": {},
            "punctuation:no_comma": {},
        }
        self.assertEqual(sorted(valid), sorted(ifeval.CHECKERS))
        for iid, kw in valid.items():
            self.assertIsNone(ifeval.validate_kwargs(iid, kw), iid)


class CheckPromptTest(unittest.TestCase):
    def test_unscorable_kwargs_make_the_prompt_unscorable_not_false(self):
        result = ifeval.check_prompt("Zebra zoo", ["keywords:letter_frequency"],
                                     [{"letter": " Z ", "let_relation": "at least", "let_frequency": 2}])
        instruction = result["instructions"][0]
        self.assertFalse(instruction["supported"])
        self.assertTrue(instruction["reference_nondeterministic"])
        self.assertNotIn("strict", instruction)
        self.assertFalse(result["prompt_scorable"])
        self.assertFalse(result["prompt_strict"])

    def test_a_valid_case_is_still_scored(self):
        result = ifeval.check_prompt("Zebra zoo", ["keywords:letter_frequency"],
                                     [{"letter": "z", "let_relation": "at least", "let_frequency": 2}])
        self.assertTrue(result["instructions"][0]["supported"])
        self.assertTrue(result["prompt_strict"])


class ReferenceContractTest(unittest.TestCase):
    """REQUIRED_KWARGS must stay in step with the vendored reference."""

    def test_required_kwargs_match_the_reference(self):
        if str(THIRD_PARTY) not in sys.path:
            sys.path.insert(0, str(THIRD_PARTY))
        try:
            from instruction_following_eval import instructions_registry
        except ImportError as error:  # optional ifeval dependencies absent
            self.skipTest(f"vendored reference not importable: {error}")
        expected = {iid: tuple(cls(iid).get_instruction_args_keys())
                    for iid, cls in instructions_registry.INSTRUCTION_DICT.items()}
        self.assertEqual(ifeval.REQUIRED_KWARGS, expected)

    def test_every_registered_type_has_a_checker(self):
        self.assertEqual(sorted(ifeval.REQUIRED_KWARGS), sorted(ifeval.CHECKERS))


if __name__ == "__main__":
    unittest.main()
