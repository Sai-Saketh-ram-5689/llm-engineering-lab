"""Small end-to-end performance run with a real cached model.

Opt-in: set LLMLAB_RUN_GPU_TESTS=1. It needs CUDA and the pinned
Qwen2.5-0.5B-Instruct snapshot in the local Hugging Face cache. It is skipped
in CI. Output goes to a temporary directory, never to results/.
"""

import os
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

RUN = os.environ.get("LLMLAB_RUN_GPU_TESTS") == "1"


@unittest.skipUnless(RUN, "set LLMLAB_RUN_GPU_TESTS=1 to run GPU integration tests")
class TestPerfEndToEnd(unittest.TestCase):
    def test_tiny_run_resume_and_validate(self):
        import torch

        from llmlab.analysis import summarize_perf, validate_perf
        from llmlab.experiments import perf
        from llmlab.registry import get_model, local_snapshot
        from llmlab.tracking import RunStore

        if not torch.cuda.is_available():
            self.skipTest("CUDA unavailable")
        if local_snapshot(get_model("qwen2.5-0.5b-instruct")) is None:
            self.skipTest("model not cached")

        config = {
            "name": "it",
            "seed": 1,
            "models": ["qwen2.5-0.5b-instruct"],
            "load_configs": [{"precision": "fp16", "quantization": "none", "device": "gpu"}],
            "workload": {"input_tokens": [32], "output_tokens": [4], "batch_sizes": [1, 2]},
            "protocol": {"repetitions": 2, "warmup_runs": 1},
            "telemetry": {"enabled": True, "interval_ms": 50},
        }
        with tempfile.TemporaryDirectory() as tmp:
            store = RunStore.create("it", config, {}, runs_dir=Path(tmp))
            counts = perf.run(config, store)
            self.assertEqual(counts["success"], 4)
            validation = validate_perf(store)
            self.assertTrue(validation["valid"], validation["issues"])
            self.assertTrue(validation["complete"])

            # Resume must be a no-op once everything is recorded.
            again = perf.run(config, RunStore.open(store.run_dir, expected_config=config))
            self.assertEqual(again["skipped_done"], 4)
            self.assertEqual(again["success"], 0)

            rows = summarize_perf(store)["conditions"]
            self.assertEqual({r["batch_size"] for r in rows}, {1, 2})
            types = {r["record_type"] for r in store.trials()}
            self.assertTrue({"load", "cold_probe", "warmup", "measured", "preflight"} <= types)

            pre = [r for r in store.trials() if r["record_type"] == "preflight"]
            scopes = {r["scope"] for r in pre}
            self.assertEqual(scopes, {"session", "group"})
            group_pre = next(r for r in pre if r["scope"] == "group")["preflight"]
            self.assertEqual(group_pre["model_context"]["revision"], get_model("qwen2.5-0.5b-instruct").revision)
            for key in ("gpu_driver_version", "gpu_temperature_c", "torch"):
                self.assertIn(key, group_pre["values"])

            measured = [r for r in store.trials() if r["record_type"] == "measured"]
            for r in measured:
                self.assertIn("spill_method", r)
                self.assertIn("request_latency_ms", r)
                if sys.platform == "win32":
                    self.assertEqual(r["spill_method"], perf.SPILL_DIRECT)
                    self.assertFalse(r["spill_detected_direct"])


if __name__ == "__main__":
    unittest.main()
