"""Synthetic tests for the pre-registered Phase 2C capacity criteria."""

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from llmlab.confirmatory.capacity import analyse_run, check_prediction, group_capacity, report_markdown  # noqa: E402

LENGTHS = [256, 512, 1024, 2048, 3072, 4096, 5120, 6144, 8192]


def rec(L, status="success", spill=False, inferred=False, ttft=None, tpot=80.0):
    return {"condition": {"input_tokens": L}, "status": status,
            "spill_detected_direct": spill if status == "success" else None,
            "spill_direct_mib": 500.0 if spill else 0.0, "exceeds_dedicated_vram": inferred,
            "ttft_ms": ttft if ttft is not None else L * 0.1, "tpot_ms": tpot, "peak_reserved_mib": 1000.0}


class TestCapacity(unittest.TestCase):
    def test_clean_run_reaches_max(self):
        records = [rec(L) for L in LENGTHS for _ in range(3)]
        cap = group_capacity(records)
        self.assertEqual(cap["max_practical_context"], 8192)
        self.assertIsNone(cap["direct_oversubscription_threshold"])
        self.assertIsNone(cap["first_failure"])

    def test_spill_and_oom(self):
        records = []
        for L in LENGTHS[:6]:
            records += [rec(L) for _ in range(3)]
        records += [rec(5120, spill=True, ttft=60_000) for _ in range(3)]
        records += [rec(6144, spill=True, inferred=True, ttft=90_000) for _ in range(2)] + [rec(6144, status="oom")]
        cap = group_capacity(records)
        self.assertEqual(cap["max_practical_context"], 4096)
        self.assertEqual(cap["max_successful_context"], 6144)
        self.assertEqual(cap["direct_oversubscription_threshold"], 5120)
        self.assertEqual(cap["inferred_oversubscription_threshold"], 6144)
        self.assertEqual(cap["first_failure"]["L"], 6144)
        deg = cap["latency_degradation"]
        self.assertEqual(deg["first_spill_L"], 5120)
        self.assertGreater(deg["ttft_ratio"], 50)

    def test_practical_requires_all_smaller_lengths(self):
        records = [rec(L) for L in LENGTHS for _ in range(3)]
        records = [r for r in records if not (r["condition"]["input_tokens"] == 1024)]
        records += [rec(1024, ttft=20_000) for _ in range(3)]  # violates TTFT criterion
        cap = group_capacity(records)
        self.assertEqual(cap["max_practical_context"], 512)

    def test_tpot_criterion(self):
        records = [rec(L, tpot=80.0 if L < 4096 else 200.0) for L in LENGTHS for _ in range(3)]
        self.assertEqual(group_capacity(records)["max_practical_context"], 3072)

    def test_prediction(self):
        clean = group_capacity([rec(L) for L in LENGTHS for _ in range(3)])
        spilled = group_capacity([rec(L, spill=L >= 5120, ttft=60_000 if L >= 5120 else None)
                                  for L in LENGTHS for _ in range(3)])
        result = check_prediction({"m|gpu-fp16-none-sdpa-cudnn": clean, "m|gpu-fp16-none-sdpa": spilled})
        self.assertTrue(all(p["holds"] for p in result), result)
        result = check_prediction({"m|gpu-fp16-none-sdpa-cudnn": spilled})
        self.assertFalse(any(p["holds"] for p in result))


class TestPracticalSchema(unittest.TestCase):
    """Regression: lengths after the first non-practical length must still carry a computed `practical` field."""

    def _cap_with_failure_at_4096(self):
        records = [rec(L) for L in LENGTHS[:5] for _ in range(3)]
        records += [rec(4096, spill=True, ttft=60_000) for _ in range(3)]
        records += [rec(5120, spill=True, ttft=60_000) for _ in range(3)]
        records += [rec(6144, status="oom") for _ in range(3)]
        records += [rec(8192) for _ in range(3)]  # a later length that meets the criteria on its own
        return group_capacity(records)

    def test_every_length_has_boolean_practical_and_meets_criteria(self):
        cap = self._cap_with_failure_at_4096()
        for p in cap["per_length"]:
            self.assertIsInstance(p["practical"], bool, p["L"])
            self.assertIsInstance(p["meets_criteria"], bool, p["L"])

    def test_prefix_rule_and_registered_maximum_unchanged(self):
        cap = self._cap_with_failure_at_4096()
        by_l = {p["L"]: p for p in cap["per_length"]}
        self.assertTrue(by_l[3072]["practical"])
        self.assertFalse(by_l[4096]["practical"])
        self.assertFalse(by_l[8192]["practical"])  # meets the criteria alone, but a smaller L fails
        self.assertTrue(by_l[8192]["meets_criteria"])
        self.assertFalse(by_l[6144]["meets_criteria"])  # OOM, 0/3 successes: not defaulted to anything
        self.assertEqual(cap["max_practical_context"], 3072)

    def test_report_renders_with_failures_oom_and_incomplete_lengths(self):
        cap = self._cap_with_failure_at_4096()
        incomplete = [rec(L) for L in LENGTHS[:3] for _ in range(2)]  # only 2 of 3 repetitions
        result = {"run": "t", "groups": {"a|b": cap, "c|d": group_capacity(incomplete)}, "H-C1": [], "H-C1_holds": False}
        text = report_markdown(result)
        self.assertIn("| a|b | 8192 |", text)
        self.assertIn("False", text)


if __name__ == "__main__":
    unittest.main()
