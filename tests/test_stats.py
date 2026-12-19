import math
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from llmlab.stats import (  # noqa: E402
    bootstrap_ci,
    describe,
    holm_bonferroni,
    mcnemar_exact,
    paired_permutation_test,
    t_critical_975,
)


class TestDescribe(unittest.TestCase):
    def test_empty(self):
        self.assertEqual(describe([])["n"], 0)
        self.assertIsNone(describe([])["mean"])

    def test_ignores_none_and_nan(self):
        self.assertEqual(describe([1.0, None, float("nan"), 3.0])["n"], 2)

    def test_small_sample_gates(self):
        d = describe([1, 2, 3])
        self.assertAlmostEqual(d["mean"], 2.0)
        self.assertAlmostEqual(d["std"], 1.0)
        self.assertIsNone(d["p90"])
        self.assertIsNone(d["p95"])
        # t(0.975, df=2) = 4.303 -> half width 4.303/sqrt(3)
        self.assertAlmostEqual(d["ci95_high"] - 2.0, 4.303 / math.sqrt(3), places=6)

    def test_percentile_gates(self):
        self.assertIsNotNone(describe(list(range(10)))["p90"])
        self.assertIsNone(describe(list(range(10)))["p95"])
        self.assertIsNotNone(describe(list(range(20)))["p95"])

    def test_cv(self):
        self.assertAlmostEqual(describe([10, 10, 10])["cv_pct"], 0.0)


class TestTCritical(unittest.TestCase):
    def test_table(self):
        self.assertAlmostEqual(t_critical_975(1), 12.706)
        self.assertAlmostEqual(t_critical_975(30), 2.042)

    def test_monotone_tail(self):
        values = [t_critical_975(df) for df in (30, 35, 40, 60, 100, 120, 1000)]
        self.assertEqual(values, sorted(values, reverse=True))
        self.assertGreater(values[-1], 1.96)


class TestBootstrap(unittest.TestCase):
    def test_gate(self):
        self.assertIsNone(bootstrap_ci([1, 2, 3]))

    def test_deterministic_and_contains_mean(self):
        data = [float(i) for i in range(1, 21)]
        a, b = bootstrap_ci(data, seed=1), bootstrap_ci(data, seed=1)
        self.assertEqual(a, b)
        self.assertLess(a[0], 10.5)
        self.assertGreater(a[1], 10.5)


class TestInference(unittest.TestCase):
    def test_mcnemar_known_value(self):
        # Historical quality comparison: 18 vs 6 discordant pairs.
        self.assertAlmostEqual(mcnemar_exact(18, 6), 0.0227, places=4)
        self.assertEqual(mcnemar_exact(0, 0), 1.0)
        self.assertAlmostEqual(mcnemar_exact(5, 5), 1.0)

    def test_permutation_detects_shift(self):
        a = [10.0 + 0.1 * i for i in range(15)]
        b = [x - 1.0 for x in a]
        result = paired_permutation_test(a, b, n_resamples=2000)
        self.assertAlmostEqual(result["mean_difference"], 1.0)
        self.assertLess(result["p_value"], 0.01)

    def test_permutation_null(self):
        a = [1.0, 2.0, 3.0, 4.0]
        result = paired_permutation_test(a, a, n_resamples=500)
        self.assertGreater(result["p_value"], 0.5)

    def test_holm(self):
        adjusted = holm_bonferroni([0.01, 0.04, 0.03])
        self.assertAlmostEqual(adjusted[0], 0.03)
        self.assertAlmostEqual(adjusted[2], 0.06)
        self.assertAlmostEqual(adjusted[1], 0.06)


if __name__ == "__main__":
    unittest.main()
