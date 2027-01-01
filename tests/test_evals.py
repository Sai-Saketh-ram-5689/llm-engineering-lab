"""Phase 3 evaluation infrastructure: synthetic examples only (no datasets)."""

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from llmlab.evals import extract as ex  # noqa: E402
from llmlab.evals import ifeval  # noqa: E402
from llmlab.evals.records import make_record, summarize, wilson_ci  # noqa: E402
from llmlab.evals.registry import ADAPTERS, load_dataset_registry  # noqa: E402

LABELS = ["A", "B", "C", "D"]


class TestNumeric(unittest.TestCase):
    def test_strict_formats(self):
        for text in ("so... The answer is 42.", "#### 42", "Answer: 42", "The final answer is **42**"):
            self.assertEqual(ex.extract_number_strict(text).value, "42", text)

    def test_strict_missing_is_format_failure(self):
        s = ex.score("numeric", "We get 42 apples in total.", "42")
        self.assertEqual(s["strict"]["outcome"], ex.FORMAT_FAILURE)
        self.assertEqual(s["normalized"]["outcome"], ex.CORRECT)

    def test_wrong_answer_is_incorrect_not_format(self):
        s = ex.score("numeric", "The answer is 41.", "42")
        self.assertEqual(s["strict"]["outcome"], ex.INCORRECT)

    def test_conflicting_strict_answers_ambiguous(self):
        s = ex.score("numeric", "The answer is 4. Wait, the answer is 5.", "5")
        self.assertEqual(s["strict"]["outcome"], ex.AMBIGUOUS)

    def test_number_normalization(self):
        self.assertTrue(ex.numbers_equal("1,234", "1234"))
        self.assertTrue(ex.numbers_equal("$18", "18"))
        self.assertTrue(ex.numbers_equal("18.00", "18"))
        self.assertTrue(ex.numbers_equal("3/4", "0.75"))
        self.assertTrue(ex.numbers_equal("50%", "0.5"))
        self.assertFalse(ex.numbers_equal("abc", "1"))

    def test_gsm8k_gold(self):
        self.assertEqual(ex.gsm8k_gold("Step 1...\n#### 1,080"), "1080")
        with self.assertRaises(ValueError):
            ex.gsm8k_gold("no marker")

    def test_no_number_at_all(self):
        s = ex.score("numeric", "I cannot solve this.", "3")
        self.assertEqual(s["normalized"]["outcome"], ex.FORMAT_FAILURE)


class TestChoice(unittest.TestCase):
    def test_strict_accepts_bare_letter_forms(self):
        for text in ("B", "(B)", "B.", "Answer: B", "The answer is B", "B) because it is red"):
            self.assertEqual(ex.extract_choice_strict(text, LABELS).value, "B", text)

    def test_strict_rejects_prose(self):
        self.assertEqual(ex.extract_choice_strict("I think it is probably B.", LABELS).status, "no_answer")

    def test_normalized_answer_is(self):
        e = ex.extract_choice_normalized("Let me think. Gravity pulls... so the answer is (C).", LABELS)
        self.assertEqual(e.value, "C")

    def test_article_a_not_extracted(self):
        e = ex.extract_choice_normalized("A plant needs light to grow.", LABELS)
        self.assertEqual(e.status, "no_answer")

    def test_multiple_marked_letters_ambiguous(self):
        e = ex.extract_choice_normalized("Either (A) or (C) could work.", LABELS)
        self.assertEqual(e.status, "ambiguous")

    def test_choice_text_fallback(self):
        e = ex.extract_choice_normalized("It is photosynthesis.", LABELS,
                                         ["respiration", "photosynthesis", "digestion", "osmosis"])
        self.assertEqual(e.value, "B")

    def test_choice_text_substring_not_matched(self):
        e = ex.extract_choice_normalized("The cat sat.", LABELS, ["at", "dog", "bird", "fish"])
        self.assertEqual(e.status, "no_answer")


class TestYesNo(unittest.TestCase):
    def test_strict(self):
        self.assertEqual(ex.extract_yesno_strict("Yes.").value, "yes")
        self.assertEqual(ex.extract_yesno_strict("false").value, "no")
        self.assertEqual(ex.extract_yesno_strict("Yes, because...").status, "no_answer")

    def test_normalized_first_word_wins_on_conflict(self):
        self.assertEqual(ex.extract_yesno_normalized("No. There is no yes-or-no rule.").value, "no")

    def test_normalized_conflict_without_verdict(self):
        self.assertEqual(ex.extract_yesno_normalized("It could be yes or no.").status, "ambiguous")


class TestAdapters(unittest.TestCase):
    def test_registry_valid(self):
        reg = load_dataset_registry()
        self.assertEqual(set(reg), set(ADAPTERS))
        self.assertTrue(all(e["kind"] == "benchmark" for e in reg.values()))

    def test_arc_numeric_labels_remapped(self):
        row = {"id": "q1", "question": "Which?", "choices": {"text": ["x", "y", "z", "w"], "label": ["1", "2", "3", "4"]},
               "answerKey": "3"}
        item = ADAPTERS["arc_easy"](row, 0)
        self.assertEqual(item.gold, "C")
        self.assertEqual(item.meta["original_labels"], ["1", "2", "3", "4"])
        self.assertIn("C. z", item.messages[0]["content"])

    def test_arc_bad_key_raises(self):
        row = {"question": "?", "choices": {"text": ["x"], "label": ["A"]}, "answerKey": "B"}
        with self.assertRaises(ValueError):
            ADAPTERS["arc_challenge"](row, 0)

    def test_other_adapters(self):
        self.assertEqual(ADAPTERS["gsm8k"]({"question": "1+1?", "answer": "...\n#### 2"}, 0).gold, "2")
        self.assertEqual(ADAPTERS["boolq"]({"question": "is it", "passage": "p", "answer": False}, 0).gold, "no")
        hs = ADAPTERS["hellaswag"]({"ctx": "He", "endings": ["a", "b", "c", "d"], "label": "2"}, 0)
        self.assertEqual(hs.gold, "C")
        mm = ADAPTERS["mmlu"]({"question": "Q", "choices": ["1", "2", "3", "4"], "answer": 3, "subject": "x"}, 0)
        self.assertEqual(mm.gold, "D")

    def test_prompt_sha_stable(self):
        a = ADAPTERS["gsm8k"]({"question": "1+1?", "answer": "#### 2"}, 0)
        b = ADAPTERS["gsm8k"]({"question": "1+1?", "answer": "#### 2"}, 5)
        self.assertEqual(a.prompt_sha, b.prompt_sha)


class TestIfeval(unittest.TestCase):
    def test_checkers(self):
        cases = [
            ("punctuation:no_comma", "hello world", {}, True),
            ("punctuation:no_comma", "hello, world", {}, False),
            ("length_constraints:nth_paragraph_first_word", "Intro.\n\n\"Second, para\n\nThird",
             {"num_paragraphs": 3, "nth_paragraph": 2, "first_word": "second"}, True),
            ("length_constraints:nth_paragraph_first_word", "One\n\nTwo", {"num_paragraphs": 3, "nth_paragraph": 2,
             "first_word": "two"}, False),
            ("detectable_format:json_format", '```json\n{"a": 1}\n```', {}, True),
            ("detectable_format:json_format", "{a: 1}", {}, False),
            ("detectable_format:title", "<<My Title>>\nbody", {}, True),
            ("startend:end_checker", "text. Is there anything else I can help with?",
             {"end_phrase": "Is there anything else I can help with?"}, True),
            ("startend:quotation", '"quoted"', {}, True),
            ("keywords:existence", "Apples and pears", {"keywords": ["apple", "pear"]}, True),
            ("keywords:forbidden_words", "a cat", {"forbidden_words": ["dog"]}, True),
            ("keywords:frequency", "x x x", {"keyword": "x", "frequency": 3, "relation": "at least"}, True),
            ("keywords:letter_frequency", "aaa", {"letter": "a", "let_frequency": 3, "let_relation": "less than"}, False),
            ("length_constraints:number_words", "one two three", {"num_words": 5, "relation": "less than"}, True),
            # Reference counts \w+ tokens, so "don't" is two words.
            ("length_constraints:number_words", "don't stop", {"num_words": 3, "relation": "at least"}, True),
            ("length_constraints:number_paragraphs", "p1 *** p2 *** p3", {"num_paragraphs": 3}, True),
            ("detectable_format:number_bullet_lists", "* a\n* b\n- c", {"num_bullets": 3}, True),
            ("detectable_format:number_highlighted_sections", "*one* and *two*", {"num_highlights": 2}, True),
            ("detectable_format:multiple_sections", "SECTION 1\na\nSECTION 2\nb",
             {"section_spliter": "SECTION", "num_sections": 2}, True),
            ("detectable_content:number_placeholders", "Dear [name] at [address]", {"num_placeholders": 2}, True),
            ("detectable_content:postscript", "Body\nP.S. bye", {"postscript_marker": "P.S."}, True),
            ("detectable_format:constrained_response", "My answer is yes.", {}, True),
            ("combination:two_responses", "first******second", {}, True),
            ("combination:two_responses", "******first******second******", {}, True),
            ("combination:two_responses", "same******same", {}, False),
            ("combination:two_responses", "a******\n******b", {}, False),
            ("combination:repeat_prompt", "Say hi. Hi!", {"prompt_to_repeat": "Say hi."}, True),
        ]
        for iid, response, kw, expected in cases:
            result = ifeval.check_prompt(response, [iid], [kw])
            self.assertEqual(result["instructions"][0]["strict"], expected, iid)

    def test_loose_mode_removes_preamble(self):
        response = "Sure, here it is:\n" + "no commas here"
        r = ifeval.check_prompt(response, ["punctuation:no_comma"], [{}])
        self.assertFalse(r["prompt_strict"])
        self.assertTrue(r["prompt_loose"])

    def test_unsupported_makes_prompt_unscorable(self):
        r = ifeval.check_prompt("hi", ["punctuation:no_comma", "unknown:instruction"], [{}, {}])
        self.assertFalse(r["prompt_scorable"])
        self.assertFalse(r["prompt_strict"])

    def test_coverage_counts(self):
        c = ifeval.coverage()
        self.assertEqual(c["n_reference_types"], 25)
        self.assertEqual(set(c["requirements"]), {
            "language:response_language", "length_constraints:number_sentences",
            "change_case:capital_word_frequency", "change_case:english_capital", "change_case:english_lowercase"})

    def test_optional_dependency_checks_report_status(self):
        for iid, kw, text in (("change_case:english_lowercase", {}, "all lowercase english text here"),
                              ("change_case:capital_word_frequency",
                               {"capital_frequency": 2, "capital_relation": "at least"}, "THE BIG dog")):
            r = ifeval.check_prompt(text, [iid], [kw])["instructions"][0]
            if r["supported"]:
                self.assertTrue(r["strict"], iid)
            else:
                self.assertIn("not installed", r["reason"])

    def test_none_kwargs_dropped(self):
        r = ifeval.check_prompt("a b", ["punctuation:no_comma"], [{"num_words": None}])
        self.assertTrue(r["prompt_strict"])


class TestRecordsAndMetrics(unittest.TestCase):
    def test_raw_output_kept_and_taxonomy(self):
        item = ADAPTERS["mmlu"]({"question": "Q", "choices": ["1", "2", "3", "4"], "answer": 1}, 0)
        outputs = ["B", "C", "I am not sure.", "The answer is B"]
        records = [make_record(item, o, "m", "rev", {"max_new_tokens": 8}) for o in outputs]
        self.assertEqual(records[2]["raw_output"], "I am not sure.")
        s = summarize(records)
        self.assertEqual(s["strict"]["correct"], 2)
        self.assertEqual(s["strict"]["incorrect"], 1)
        self.assertEqual(s["strict"]["format_failure"], 1)
        self.assertAlmostEqual(s["strict"]["accuracy_given_answer"], 2 / 3)

    def test_wilson(self):
        lo, hi = wilson_ci(50, 100)
        self.assertAlmostEqual(lo, 0.4038, places=3)
        self.assertAlmostEqual(hi, 0.5962, places=3)
        self.assertIsNone(wilson_ci(0, 0))
        lo, hi = wilson_ci(0, 10)
        self.assertEqual(lo, 0.0)


class TestPilotHelpers(unittest.TestCase):
    def test_split_thinking(self):
        from llmlab.evals.pilot import split_thinking

        self.assertEqual(split_thinking([1, 2, 9, 3, 4], 9), ([1, 2, 9], [3, 4], True))
        self.assertEqual(split_thinking([1, 2, 3], 9), ([1, 2, 3], [], False))
        self.assertEqual(split_thinking([1, 2], None), ([], [1, 2], None))


class TestPools(unittest.TestCase):
    def setUp(self):
        import tempfile

        self.tmp = Path(tempfile.mkdtemp())

    def _rows(self, n, prefix="q"):
        return [{"question": f"{prefix} {i}", "passage": f"passage {i % 40}", "answer": True} for i in range(n)]

    def test_allocate_disjoint_deterministic_and_sized(self):
        from llmlab.evals import pools

        a = pools.allocate("gsm8k", 1319)
        self.assertEqual(a, pools.allocate("gsm8k", 1319))
        self.assertEqual({k: len(v) for k, v in a.items()}, pools.POOL_SIZES)
        flat = [i for v in a.values() for i in v]
        self.assertEqual(len(flat), len(set(flat)))
        self.assertNotEqual(a["pilot"], pools.allocate("boolq", 1319)["pilot"])

    def test_too_small_split_fails_closed(self):
        from llmlab.evals import pools

        with self.assertRaises(pools.PoolError):
            pools.allocate("tiny", pools.required_total() - 1)

    def test_freeze_verify_and_confirmatory_reserved(self):
        from llmlab.evals import pools

        rows = self._rows(400)
        saved = pools.freeze("boolq", rows, "validation", "r" * 40, ["f:abc"], samples_dir=self.tmp)
        self.assertEqual(pools.freeze("boolq", rows, "validation", "r" * 40, samples_dir=self.tmp), saved)
        with self.assertRaises(pools.PoolError):
            pools.freeze("boolq", rows[:-1] + [{"question": "changed", "passage": "x"}], "validation", "r" * 40,
                         samples_dir=self.tmp)
        with self.assertRaises(pools.PoolError):
            pools.indices("boolq", "confirmatory", samples_dir=self.tmp)
        self.assertEqual(len(pools.indices("boolq", "pilot", samples_dir=self.tmp)), 50)
        self.assertTrue(pools.verify_all(self.tmp)["ok"])

    def test_overlap_detection(self):
        from llmlab.evals import pools

        rows = self._rows(400)
        pools.freeze("boolq", rows, "validation", "r" * 40, samples_dir=self.tmp)
        passages = pools.eval_pool_passages(self.tmp)
        shared = next(iter(passages))
        # An attention item sharing a passage with the evaluation pools must be rejected.
        pools.write_attention_pool([{"dataset": "boolq", "split": "train", "index": 0, "fingerprint": "zz",
                                     "passage": shared}], {}, samples_dir=self.tmp)
        with self.assertRaises(pools.PoolError):
            pools.verify_all(self.tmp)

    def test_content_overlap_across_pools_detected(self):
        from llmlab.evals import pools

        entries = [{"pool": "pilot", "dataset": "arc_easy", "split": "test", "index": 1, "fingerprint": "same"},
                   {"pool": "attention_backend", "dataset": "arc_easy", "split": "validation", "index": 7,
                    "fingerprint": "same"}]
        self.assertEqual(len(pools.find_overlaps(entries)), 1)
        ok = [{"pool": "pilot", "dataset": "arc_easy", "split": "test", "index": 1, "fingerprint": "a"},
              {"pool": "pilot", "dataset": "arc_challenge", "split": "test", "index": 1, "fingerprint": "b"}]
        self.assertEqual(pools.find_overlaps(ok), [])

    def test_frozen_pool_files_in_repository_are_disjoint(self):
        """Runs against the real frozen allocations once they exist (vacuous before)."""
        from llmlab.evals import pools

        if pools.SAMPLES_DIR.exists() and any(pools.SAMPLES_DIR.glob("*.json")):
            self.assertTrue(pools.verify_all()["ok"])

    def test_fingerprint_normalizes_whitespace_and_case(self):
        from llmlab.evals.pools import fingerprint

        self.assertEqual(fingerprint({"question": "What  is X?"}), fingerprint({"question": "what is x?"}))
        self.assertNotEqual(fingerprint({"question": "a"}), fingerprint({"question": "b"}))


if __name__ == "__main__":
    unittest.main()
