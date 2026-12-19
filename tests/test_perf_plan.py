import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from llmlab.analysis import _capacity, exceeded_dedicated, summarize_perf, validate_perf  # noqa: E402
from llmlab.experiments.perf import build_plan  # noqa: E402
from llmlab.tracking import RunStore  # noqa: E402

CONFIG = {
    "name": "plan_test",
    "seed": 7,
    "models": ["qwen2.5-0.5b-instruct"],
    "load_configs": [
        {"precision": "fp16", "quantization": "none", "device": "gpu"},
        {"precision": "fp16", "quantization": "nf4", "device": "gpu"},
    ],
    "workload": {"input_tokens": [64, 128], "output_tokens": [8], "batch_sizes": [1, 2]},
    "protocol": {"repetitions": 3},
}


class TestBuildPlan(unittest.TestCase):
    def test_counts(self):
        plan = build_plan(CONFIG)
        self.assertEqual(len(plan), 2)
        self.assertEqual(sum(len(g.trials) for g in plan), 2 * 2 * 2 * 3)

    def test_deterministic(self):
        a = [t.trial_key for g in build_plan(CONFIG) for t in g.trials]
        b = [t.trial_key for g in build_plan(CONFIG) for t in g.trials]
        self.assertEqual(a, b)

    def test_unique_keys(self):
        keys = [t.trial_key for g in build_plan(CONFIG) for t in g.trials]
        self.assertEqual(len(keys), len(set(keys)))

    def test_seed_changes_order_not_keys(self):
        other = {**CONFIG, "seed": 8}
        a = [t.trial_key for g in build_plan(CONFIG) for t in g.trials]
        b = [t.trial_key for g in build_plan(other) for t in g.trials]
        self.assertEqual(set(a), set(b))
        self.assertNotEqual(a, b)

    def test_capacity_mode_is_ascending(self):
        cfg = {**CONFIG, "protocol": {"repetitions": 1, "mode": "capacity"}}
        for group in build_plan(cfg):
            order = [(t.condition["batch_size"], t.condition["input_tokens"]) for t in group.trials]
            self.assertEqual(order, sorted(order))

    def test_invalid_load_config_rejected(self):
        bad = {**CONFIG, "load_configs": [{"precision": "fp16", "quantization": "nf4", "device": "cpu"}]}
        with self.assertRaises(ValueError):
            build_plan(bad)


class TestValidation(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.store = RunStore.create("v", CONFIG, {}, runs_dir=Path(self.tmp.name))
        self.plan = build_plan(CONFIG)

    def tearDown(self):
        self.tmp.cleanup()

    def _record(self, trial, **overrides):
        record = {
            "record_type": "measured",
            "trial_key": trial.trial_key,
            "group_key": trial.group_key,
            "condition": trial.condition,
            "model": trial.condition["model"],
            "load_config": trial.condition["load_config"],
            "status": "success",
            "ttft_ms": 20.0,
            "tpot_ms": 10.0,
            "e2e_ms": 100.0,
            "e2e_output_tokens_per_s": 80.0,
            "output_tokens_per_sequence": 8,
            "itl_ms": [10.0] * 7,
            "output_length_ok": True,
        }
        record.update(overrides)
        return record

    def test_complete_valid_run(self):
        for group in self.plan:
            for trial in group.trials:
                self.store.append_trial(self._record(trial))
        result = validate_perf(self.store)
        self.assertTrue(result["valid"])
        self.assertTrue(result["complete"])
        summary = summarize_perf(self.store)
        self.assertEqual(len(summary["conditions"]), 8)
        self.assertTrue(all(row["n_success"] == 3 for row in summary["conditions"]))

    def test_detects_missing_and_implausible(self):
        trial = self.plan[0].trials[0]
        self.store.append_trial(self._record(trial, ttft_ms=200.0))
        result = validate_perf(self.store)
        self.assertFalse(result["complete"])
        self.assertFalse(result["valid"])
        self.assertTrue(any("TTFT exceeds E2E" in issue for issue in result["issues"]))

    def test_oom_counts_as_completed_not_success(self):
        trial = self.plan[0].trials[0]
        self.store.append_trial(
            {"record_type": "measured", "trial_key": trial.trial_key, "group_key": trial.group_key,
             "condition": trial.condition, "status": "oom", "error": "CUDA out of memory"}
        )
        result = validate_perf(self.store)
        self.assertEqual(result["completed_trials"], 1)
        row = summarize_perf(self.store)["conditions"][0]
        self.assertEqual(row["n_oom"], 1)
        self.assertEqual(row["n_success"], 0)


class TestCapacityValidation(unittest.TestCase):
    def test_trials_after_first_oom_are_not_missing(self):
        cfg = {**CONFIG, "load_configs": CONFIG["load_configs"][:1],
               "protocol": {"repetitions": 1, "mode": "capacity"}}
        with tempfile.TemporaryDirectory() as tmp:
            store = RunStore.create("cap", cfg, {}, runs_dir=Path(tmp))
            trials = build_plan(cfg)[0].trials  # 4 trials, ascending
            for trial, status in zip(trials[:2], ["success", "oom"]):
                store.append_trial({
                    "record_type": "measured", "trial_key": trial.trial_key,
                    "group_key": trial.group_key, "condition": trial.condition, "status": status,
                    "ttft_ms": 1.0, "e2e_ms": 2.0, "output_tokens_per_sequence": 1,
                })
            result = validate_perf(store)
            self.assertEqual(result["not_run_after_capacity_oom"], 2)
            self.assertEqual(result["missing_trials"], 0)
            self.assertTrue(result["complete"])


class TestSysmemFallbackAndCapacity(unittest.TestCase):
    def test_raw_flag_preferred(self):
        self.assertTrue(exceeded_dedicated({"exceeds_dedicated_vram": True, "peak_reserved_mib": 1}, 4096))

    def test_derived_from_reserved(self):
        self.assertTrue(exceeded_dedicated({"peak_reserved_mib": 5000.0}, 4095.5))
        self.assertFalse(exceeded_dedicated({"peak_reserved_mib": 3000.0}, 4095.5))
        self.assertIsNone(exceeded_dedicated({"peak_reserved_mib": 3000.0}, None))

    def test_capacity_definitions(self):
        base = {"model": "m", "load_config": "c", "batch_size": 1, "output_tokens": 16, "n_error": 0}
        rows = [
            {**base, "input_tokens": 2048, "n_success": 2, "n_oom": 0, "n_exceeds_dedicated_vram": 0},
            {**base, "input_tokens": 4096, "n_success": 2, "n_oom": 0, "n_exceeds_dedicated_vram": 0},
            {**base, "input_tokens": 8192, "n_success": 2, "n_oom": 0, "n_exceeds_dedicated_vram": 2},
            {**base, "input_tokens": 12288, "n_success": 0, "n_oom": 1, "n_exceeds_dedicated_vram": 0},
        ]
        cap = _capacity(rows)[0]
        self.assertEqual(cap["max_input_within_dedicated_vram"], 4096)
        self.assertEqual(cap["max_input_any_success"], 8192)
        self.assertEqual(cap["min_input_oom"], 12288)


if __name__ == "__main__":
    unittest.main()
