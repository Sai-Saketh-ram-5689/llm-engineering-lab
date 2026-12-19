"""Synthetic tests for the Phase 2E paired KV-cache analysis."""

import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from llmlab.confirmatory.kv_cache import analyse, make_pairs  # noqa: E402


def records(effect_long=0.3, effect_short=1.0, reps=10, seed=0):
    rng = np.random.default_rng(seed)
    out = []
    for inp, outp in ((32, 32), (512, 128)):
        effect = effect_short if inp == 32 else effect_long
        for rep in range(reps):
            base = 1000 * rng.normal(1, 0.02)
            for cache in (True, False):
                e2e = base * (effect if cache else 1.0) * rng.normal(1, 0.01)
                out.append({"model": "m", "load_config": "c", "repetition": rep, "status": "success",
                            "output_length_ok": True, "spill_detected_direct": False, "exceeds_dedicated_vram": False,
                            "condition": {"input_tokens": inp, "output_tokens": outp, "batch_size": 1, "use_cache": cache},
                            "e2e_ms": e2e, "ttft_ms": 50.0})
    return out


class TestKvCache(unittest.TestCase):
    def test_detects_large_effect_and_null(self):
        result = analyse(records())
        by_in = {c["input_tokens"]: c for c in result["cells"]}
        self.assertEqual(by_in[512]["decision"], "cache faster")
        self.assertAlmostEqual(by_in[512]["geo_mean_ratio_cache_over_nocache"], 0.3, delta=0.02)
        self.assertEqual(by_in[32]["decision"], "no difference detected")
        lo, hi = by_in[32]["ci95"]
        self.assertLess(lo, 1.0)
        self.assertGreater(hi, 1.0)

    def test_failed_partner_drops_pair_with_reason(self):
        recs = records(reps=3)
        recs[1]["status"] = "oom"  # cache-off partner of first pair
        pairs, dropped = make_pairs(recs)
        self.assertEqual(len(dropped), 1)
        self.assertIn("oom", dropped[0]["reason"])
        self.assertEqual(sum(len(v) for v in pairs.values()), 5)

    def test_cache_slower_detected(self):
        result = analyse(records(effect_short=1.10))
        by_in = {c["input_tokens"]: c for c in result["cells"]}
        self.assertEqual(by_in[32]["decision"], "cache slower")


if __name__ == "__main__":
    unittest.main()
