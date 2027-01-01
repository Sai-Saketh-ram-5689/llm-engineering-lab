"""Pure-logic tests for the Phase 2H host-scheduling diagnostic (no GPU)."""

import unittest

import numpy as np

from llmlab.diagnostics import host_scheduling as hs


class TestClusteringStats(unittest.TestCase):
    def test_runs_test_detects_clustering(self):
        clustered = [True] * 20 + [False] * 20
        alternating = [True, False] * 20
        self.assertLess(hs.runs_test(clustered)["z"], -3)
        self.assertGreater(hs.runs_test(alternating)["z"], 3)
        self.assertIsNone(hs.runs_test([True, True])["z"])

    def test_episodes_and_transitions(self):
        flags = [False, True, True, False, True, False, False]
        self.assertEqual(hs.episodes(flags), [2, 1])
        t = hs.transition_matrix(flags)
        self.assertAlmostEqual(t["p_slow_given_slow"], 1 / 3)
        self.assertAlmostEqual(t["p_slow_given_normal"], 2 / 3)

    def test_classify_slow_is_label_only(self):
        vals = [10, 10, 10, 10, 10, 20, 30, 30, 30, 30]
        cells = ["a"] * 5 + ["b"] * 5
        self.assertEqual(hs.classify_slow(vals, cells), [False] * 5 + [False] * 5)
        self.assertEqual(hs.classify_slow([10] * 4 + [16], ["a"] * 5), [False] * 4 + [True])


class TestEstimators(unittest.TestCase):
    def test_newey_west_recovers_slope(self):
        rng = np.random.default_rng(0)
        x = rng.normal(size=500)
        e = np.convolve(rng.normal(size=520), np.ones(20) / 20, mode="valid")[:500]  # autocorrelated noise
        y = 1.0 + 2.0 * x + e
        nw = hs.newey_west_ols(y, x[:, None])
        self.assertAlmostEqual(nw["beta"][1], 2.0, delta=0.1)
        self.assertTrue(np.all(nw["se"] > 0))

    def test_block_bootstrap_diff(self):
        vals = [1.0] * 50 + [2.0] * 50
        grp = [False] * 50 + [True] * 50
        blocks = [i // 10 for i in range(100)]
        d = hs.block_bootstrap_diff(vals, grp, blocks, n_boot=500)
        self.assertAlmostEqual(d["diff"], 1.0)
        self.assertLessEqual(d["ci95"][0], 1.0)

    def test_calibration_rule(self):
        classes = [1] * 8 + [0] * 4
        rows = [(i % 8, i % 8, 150.0 + (i % 3)) for i in range(60)] + [(8 + i % 4, 8 + i % 4, 100.0 + (i % 3))
                                                                      for i in range(60)]
        ev = hs.evaluate_calibration([{"workers": 12, "windows": rows}], classes)
        self.assertTrue(ev["heterogeneous"])
        self.assertTrue(ev["reliable"])
        same = [(r[0], r[1], 100.0) for r in rows]
        self.assertFalse(hs.evaluate_calibration([{"workers": 12, "windows": same}], classes)["reliable"])
        self.assertFalse(hs.evaluate_calibration([{"workers": 1, "windows": rows}], [1] * 12)["reliable"])


class TestProfileSummary(unittest.TestCase):
    def test_gaps_and_busy_fraction(self):
        class R:
            def __init__(self, s, e):
                self.start, self.end = s, e

        class E:
            def __init__(self, name, dev, s, e):
                self.name, self.device_type, self.time_range = name, dev, R(s, e)

        class P:
            def events(self):
                return [E("k1", "DeviceType.CUDA", 0, 10), E("k2", "DeviceType.CUDA", 20, 30),
                        E("cudaLaunchKernel", "DeviceType.CPU", 0, 1), E("cudaLaunchKernel", "DeviceType.CPU", 15, 16),
                        E("cudaStreamSynchronize", "DeviceType.CPU", 30, 40)]

        s = hs.summarize_profile(P())
        self.assertAlmostEqual(s["gpu_busy_fraction"], 20 / 30)
        self.assertEqual(s["gpu_idle_gap_us"]["median"], 10)
        self.assertEqual(s["launch_interval_us"]["median"], 15)
        self.assertAlmostEqual(s["sync_ms"], 0.01)


if __name__ == "__main__":
    unittest.main()
