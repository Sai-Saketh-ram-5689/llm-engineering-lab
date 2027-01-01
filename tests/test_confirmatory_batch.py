"""Synthetic tests for the pre-registered Phase 2B analysis (no real data)."""

import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from llmlab.confirmatory import batch_scaling as bs  # noqa: E402


def synthetic_rows(tpot_growth: float = 1.02, seed: int = 0, sessions=("1", "2", "3")) -> list[dict]:
    """Ideal overhead-bound behaviour: TPOT nearly flat, throughput ~ B."""
    rng = np.random.default_rng(seed)
    rows = []
    for session in sessions:
        for model, cfg in bs.CONFIGS:
            for b in bs.BATCH_SIZES:
                for rep in range(bs.REPS_PER_SESSION):
                    tpot = 75.0 * (tpot_growth ** np.log2(b)) * rng.normal(1, 0.03)
                    rows.append({
                        "session": session, "run_id": f"r{session}", "model": model, "load_config": cfg,
                        "batch_size": b, "repetition": rep, "status": "success", "output_length_ok": True,
                        "spill_detected_direct": False, "exceeds_dedicated_vram": False, "throttle_reasons": [],
                        "tpot_ms": tpot, "decode_tokens_per_s": 1000.0 * b / tpot,
                        "gpu_energy_per_output_token_j": 1.5 / b * rng.normal(1, 0.1),
                        **{m: 1.0 for m in bs.SECONDARY_METRICS
                           if m not in ("tpot_ms", "decode_tokens_per_s", "gpu_energy_per_output_token_j")},
                    })
    return rows


class TestDecisions(unittest.TestCase):
    def test_supported_when_overhead_bound(self):
        result = bs.analyse(synthetic_rows())
        decisions = {(p["hypothesis"], p["load_config"], p["model"]): p["decision"] for p in result["primary"]}
        self.assertEqual(len(decisions), 9)
        self.assertTrue(all(d == "supported" for d in decisions.values()), decisions)

    def test_not_supported_when_tpot_scales_linearly(self):
        result = bs.analyse(synthetic_rows(tpot_growth=2.0))
        h1 = [p for p in result["primary"] if p["hypothesis"] == "H-B1"]
        h2 = [p for p in result["primary"] if p["hypothesis"] == "H-B2"]
        self.assertTrue(all(p["decision"] == "not supported" for p in h1 + h2))

    def test_missing_sessions_flagged(self):
        result = bs.analyse(synthetic_rows(sessions=("1",)))
        self.assertTrue(all("only 1 of 3" in p["decision"] for p in result["primary"]))

    def test_inconclusive_when_ci_spans_threshold(self):
        h = bs.Hypothesis("X", "m", "greater", 16.0, "")
        self.assertEqual(bs.decide(h, 15.0, 17.0, [16.5] * 3), "inconclusive (CI contains threshold)")
        self.assertEqual(bs.decide(h, 16.5, 17.0, [16.6, 15.9, 16.8]), "inconclusive (session inconsistency)")
        self.assertEqual(bs.decide(h, 10.0, 12.0, [11] * 3), "not supported")


class TestExclusions(unittest.TestCase):
    def test_failures_and_spill_excluded_with_reason(self):
        rows = synthetic_rows()[:4]
        rows[0] = {**rows[0], "status": "oom"}
        rows[1] = {**rows[1], "spill_detected_direct": True}
        rows[2] = {**rows[2], "output_length_ok": False}
        included, excluded = bs.apply_exclusions(rows)
        self.assertEqual(len(included), 1)
        reasons = [e["exclusion_reason"] for e in excluded]
        self.assertEqual(reasons, ["status=oom", "direct sysmem spill", "generated length != requested"])


class TestStatistics(unittest.TestCase):
    def test_bootstrap_ratio_covers_truth(self):
        rng = np.random.default_rng(1)
        high = {s: list(rng.normal(20, 1, 10)) for s in "abc"}
        low = {s: list(rng.normal(10, 0.5, 10)) for s in "abc"}
        point, lo, hi = bs.stratified_ratio_bootstrap(high, low, 0.95, n_boot=2000)
        self.assertLess(lo, 2.0)
        self.assertGreater(hi, 2.0)
        self.assertLess(lo, point)
        self.assertLess(point, hi)

    def test_hedges_g_sign_and_size(self):
        self.assertGreater(bs.hedges_g([2, 3, 4, 5], [0, 1, 2, 1]), 0)
        self.assertIsNone(bs.hedges_g([1], [2, 3]))
        self.assertIsNone(bs.hedges_g([1, 1], [1, 1]))

    def test_report_renders(self):
        text = bs.report_markdown(bs.analyse(synthetic_rows()))
        self.assertIn("H-B1", text)
        self.assertIn("supported", text)


class TestRunDiscovery(unittest.TestCase):
    def test_name_read_from_config_as_the_runner_writes_it(self):
        import json
        import tempfile
        from pathlib import Path

        from llmlab.confirmatory import batch_scaling as bs

        tmp = Path(tempfile.mkdtemp())
        for i, name in enumerate(["confirm_batch_scaling_s1", "other_run"]):
            d = tmp / f"run{i}"
            d.mkdir()
            (d / "manifest.json").write_text(json.dumps({"run_id": f"x{i}", "config": {"name": name}}))
        self.assertEqual([p.name for p in bs.find_session_runs(tmp)], ["run0"])
        self.assertEqual(bs.run_name({"config": {"name": "confirm_batch_scaling_s2"}}), "confirm_batch_scaling_s2")


if __name__ == "__main__":
    unittest.main()
