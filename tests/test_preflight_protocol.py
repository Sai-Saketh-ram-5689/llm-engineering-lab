"""Tests for preflight capture, blocked ordering, spill detection and statuses.

All tests run without a GPU or torch: capture() records unreadable items in
``unavailable`` instead of failing.
"""

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from llmlab.experiments.perf import (  # noqa: E402
    DEFAULT_PROTOCOL,
    SPILL_DIRECT,
    SPILL_INFERRED,
    _spill,
    build_plan,
)
from llmlab.preflight import MANUAL_SETTINGS, POWER_OVERLAYS, capture  # noqa: E402
from llmlab.tracking import COMPLETED_STATUSES  # noqa: E402

BASE = {
    "name": "block_test",
    "seed": 11,
    "models": ["qwen2.5-0.5b-instruct"],
    "load_configs": [{"precision": "fp16", "quantization": "none", "device": "gpu"}],
    "workload": {
        "input_tokens": [32, 512],
        "output_tokens": [32, 128],
        "batch_sizes": [1, 4],
        "use_cache": [True, False],
    },
    "protocol": {"repetitions": 3, "block_on": ["use_cache"]},
}


class TestBlockedOrdering(unittest.TestCase):
    def test_pairs_are_adjacent(self):
        (group,) = build_plan(BASE)
        trials = group.trials
        self.assertEqual(len(trials), 2 * 2 * 2 * 2 * 3)
        for i in range(0, len(trials), 2):
            a, b = trials[i], trials[i + 1]
            strip = lambda t: {k: v for k, v in t.condition.items() if k != "use_cache"}  # noqa: E731
            self.assertEqual(strip(a), strip(b))
            self.assertEqual(a.repetition, b.repetition)
            self.assertNotEqual(a.condition["use_cache"], b.condition["use_cache"])

    def test_within_pair_order_is_randomized(self):
        (group,) = build_plan(BASE)
        firsts = [group.trials[i].condition["use_cache"] for i in range(0, len(group.trials), 2)]
        self.assertIn(True, firsts)
        self.assertIn(False, firsts)

    def test_same_keys_as_unblocked(self):
        unblocked = {**BASE, "protocol": {"repetitions": 3}}
        a = {t.trial_key for g in build_plan(BASE) for t in g.trials}
        b = {t.trial_key for g in build_plan(unblocked) for t in g.trials}
        self.assertEqual(a, b)


class TestExcludeGroups(unittest.TestCase):
    def test_confirmatory_session_configs(self):
        import yaml

        from llmlab.confirmatory.batch_scaling import BATCH_SIZES, CONFIGS, REPS_PER_SESSION

        orders = []
        for s in (1, 2, 3):
            path = ROOT / "configs" / "experiments" / f"confirm_batch_scaling_s{s}.yaml"
            config = yaml.safe_load(path.read_text(encoding="utf-8"))
            plan = build_plan(config)
            self.assertEqual({(g.model_key, g.load_config.label) for g in plan}, set(CONFIGS))
            for g in plan:
                self.assertEqual(len(g.trials), len(BATCH_SIZES) * REPS_PER_SESSION)
            orders.append([t.trial_key for g in plan for t in g.trials])
        # Same trials in every session, different order.
        self.assertEqual(set(orders[0]), set(orders[1]))
        self.assertNotEqual(orders[0], orders[1])


class TestSpill(unittest.TestCase):
    protocol = {**DEFAULT_PROTOCOL, "spill_threshold_mib": 64}

    def test_no_counters_falls_back_to_inferred(self):
        out = _spill(None, {}, None, self.protocol)
        self.assertEqual(out["spill_method"], SPILL_INFERRED)
        self.assertIsNone(out["spill_detected_direct"])

    def test_direct_spill_detected(self):
        before = {"proc_shared_mib": 76.0}
        out = _spill(before, {"win_proc_shared_max_mib": 460.0}, {"proc_shared_mib": 80.0}, self.protocol)
        self.assertEqual(out["spill_method"], SPILL_DIRECT)
        self.assertAlmostEqual(out["spill_direct_mib"], 384.0)
        self.assertTrue(out["spill_detected_direct"])

    def test_small_change_not_spill(self):
        before = {"proc_shared_mib": 76.0}
        out = _spill(before, {"win_proc_shared_max_mib": 90.0}, {"proc_shared_mib": 77.0}, self.protocol)
        self.assertFalse(out["spill_detected_direct"])


class TestPreflightCapture(unittest.TestCase):
    def test_structure_and_explicit_gaps(self):
        report = capture(manual={"nvidia_sysmem_fallback_policy": "driver default"}, include_cpu_sample=False)
        for key in ("captured_at", "values", "unavailable", "manual"):
            self.assertIn(key, report)
        # Nothing may be silently absent: every value key is either read or explained.
        overlap = set(report["values"]) & set(report["unavailable"])
        self.assertEqual(overlap, set())
        for reason in report["unavailable"].values():
            self.assertIsInstance(reason, str)
            self.assertTrue(reason)
        self.assertEqual(
            report["manual"]["nvidia_sysmem_fallback_policy"]["value"], "driver default"
        )
        for key in MANUAL_SETTINGS:
            self.assertIn("how_to_check", report["manual"][key])

    def test_extra_manual_keys_kept(self):
        report = capture(manual={"room_temperature_c": "27"}, include_cpu_sample=False)
        self.assertEqual(report["manual"]["room_temperature_c"]["value"], "27")

    def test_known_overlays_are_lowercase_guids(self):
        for guid in POWER_OVERLAYS:
            self.assertEqual(guid, guid.lower())
            self.assertEqual(len(guid), 36)


class TestStatuses(unittest.TestCase):
    def test_deterministic_outcomes_not_retried(self):
        for status in ("success", "oom", "timeout", "skipped_preflight"):
            self.assertIn(status, COMPLETED_STATUSES)
        self.assertNotIn("error", COMPLETED_STATUSES)


if __name__ == "__main__":
    unittest.main()
