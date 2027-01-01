"""Pure-logic tests for the Phase 2D-F study code (no GPU, no model)."""

import unittest

from llmlab.confirmatory import attention_backends as ab
from llmlab.confirmatory import attention_numerics as an
from llmlab.evals.data import sample_indices, select_files


class TestDesign(unittest.TestCase):
    def test_block_plan_is_abba_and_deterministic(self):
        plan = ab.block_plan()
        self.assertEqual(plan, ab.block_plan())
        self.assertEqual(plan[0], plan[3])
        self.assertEqual(plan[1], plan[2])
        self.assertNotEqual(plan[0], plan[1])

    def test_arms_partition_by_implementation(self):
        self.assertEqual(ab.arms_for("eager"), ["eager"])
        self.assertEqual(set(ab.arms_for("sdpa")), set(ab.ARMS) - {"eager"})

    def test_family_levels(self):
        self.assertAlmostEqual(ab.CI_TWO_SIDED, 1 - 0.05 / 6)
        self.assertAlmostEqual(ab.CI_EQUIVALENCE, 1 - 0.1 / 6)


class TestAttribution(unittest.TestCase):
    def test_label_size(self):
        L = 4096
        self.assertEqual(ab.label_size(14 * L * L * 4, L), "scores [hq,L,L] fp32")
        self.assertEqual(ab.label_size(L * L * 4 + 512, L), "mask/bias [L,L] fp32")  # allocator rounding
        self.assertIsNone(ab.label_size(12345, L))

    def test_replay_peak_tracks_live_set(self):
        events = [
            {"action": "alloc", "addr": 1, "size": 100},
            {"action": "alloc", "addr": 2, "size": 50},
            {"action": "free_requested", "addr": 1, "size": 100},
            {"action": "free_completed", "addr": 1, "size": 100},
            {"action": "alloc", "addr": 3, "size": 20},
            {"action": "free_requested", "addr": 999, "size": 10},  # pre-existing block: ignored
        ]
        rep = ab.replay_peak(events)
        self.assertEqual(rep["peak_bytes"], 150)
        self.assertEqual(sorted(b["addr"] for b in rep["live_at_peak"]), [1, 2])

    def test_attribute_named_fraction(self):
        L = 1024
        big = 14 * L * L * 4
        events = [{"action": "alloc", "addr": 1, "size": big, "frames": [{"filename": "x/transformers/sdpa.py",
                                                                           "line": 1, "name": "f"}]},
                  {"action": "alloc", "addr": 2, "size": 12345}]
        a = ab.attribute(events, L)
        self.assertTrue(a["explained"])
        self.assertEqual(a["groups"][0]["label"], "scores [hq,L,L] fp32")
        self.assertIn("sdpa.py", a["groups"][0]["frame"])

    def test_kernel_category(self):
        self.assertEqual(ab.kernel_category("cudnn_generated_fort_native_sdpa_sm80_flash_fprop"), "attention_fused")
        self.assertEqual(ab.kernel_category("void cunn_SoftMaxForward<4, float>"), "softmax")
        self.assertEqual(ab.kernel_category("ampere_fp16_s16816gemm_fp16_128x64"), "gemm")
        self.assertEqual(ab.kernel_category("vectorized_elementwise_kernel"), "elementwise_other")


def _timed(arm, L, block, values, spilled=False):
    return [{"type": "timed", "arm": arm, "L": L, "block": block, "attempt": 0, "status": "ok", "cuda_ms": v,
             "spilled": spilled, "impl": "sdpa"} for v in values]


class TestDecisions(unittest.TestCase):
    def test_hd2_hd3_rules(self):
        self.assertEqual(ab.decide_hd2({"status": "ok", "ci_low": 0.1, "ci_high": 0.2}), "supported")
        self.assertEqual(ab.decide_hd2({"status": "ok", "ci_low": 1.1, "ci_high": 1.2}), "contradicted")
        self.assertEqual(ab.decide_hd2({"status": "ok", "ci_low": 0.9, "ci_high": 1.1}), "inconclusive")
        self.assertEqual(ab.decide_hd3({"status": "ok", "ci_low": 1.8, "ci_high": 2.2}),
                         "supported (anomaly not replicated)")
        self.assertEqual(ab.decide_hd3({"status": "ok", "ci_low": 0.95, "ci_high": 1.1}), "anomaly replicated")
        self.assertEqual(ab.decide_hd3({"status": "not_evaluable"}), "not evaluable")

    def test_ratio_test_and_spill_rule(self):
        timed = (_timed("sdpa_cudnn", 4096, 1, [100, 102, 98]) + _timed("sdpa_cudnn", 4096, 2, [101, 99, 100])
                 + _timed("sdpa_default", 4096, 1, [1000, 1010, 990]) + _timed("sdpa_default", 4096, 2, [1000] * 3))
        t = ab.ratio_test(timed, ("sdpa_cudnn", 4096), ("sdpa_default", 4096))
        self.assertEqual(t["status"], "ok")
        self.assertAlmostEqual(t["ratio"], 0.1, places=2)
        self.assertLess(t["ci_high"], 1.0)
        spilled = _timed("sdpa_default", 2048, 1, [1, 1], spilled=True) + _timed("sdpa_default", 2048, 1, [1])
        self.assertTrue(ab._times_by_block(spilled, "sdpa_default", 2048)[1]["not_evaluable"])

    def test_analyse_on_synthetic_records(self):
        recs = [{"type": "session_start", "confirmatory": True}]
        for block, impl in enumerate(ab.block_plan()):
            recs.append({"type": "block_start", "block": block, "impl": impl, "attempt": 0})
            for arm in ab.arms_for(impl):
                for L in ab.CORE_LENGTHS:
                    base = {"sdpa_cudnn": 0.1, "eager": 0.5}.get(arm, 1.0)
                    recs += [{**r, "impl": impl} for r in _timed(arm, L, block, [base * L, base * L * 1.01])]
                    mem = {"sdpa_cudnn": 0.05 * L, "eager": 0.4 * L}.get(arm, 0.5 * L)
                    recs.append({"type": "memory", "arm": arm, "L": L, "block": block, "attempt": 0,
                                 "status": "ok", "peak_extra_mib": mem, "impl": impl})
            recs.append({"type": "block_end", "block": block, "impl": impl, "attempt": 0})
        for arm in ab.arms_for("sdpa"):
            for L in ab.CORE_LENGTHS:
                recs.append({"type": "profile", "arm": arm, "L": L, "status": "ok",
                             "backend_observed": "cudnn" if arm == "sdpa_cudnn" else "math (fp32 GEMMs)"})
        res = ab.analyse(recs)
        self.assertTrue(res["blocks_complete"])
        self.assertEqual(res["H-D1"]["decision"], "supported")
        self.assertEqual(res["H-D2"]["4096"]["decision"], "supported")
        self.assertEqual(res["H-D3"]["decision"], "supported (anomaly not replicated)")
        self.assertEqual(res["H-D4"]["decision"], "supported")
        self.assertIn("H-D1", ab.report_markdown(res))

    def test_incomplete_attempt_is_ignored(self):
        recs = _timed("sdpa_cudnn", 512, 0, [1.0]) + [{"type": "block_end", "block": 0, "attempt": 1}]
        self.assertEqual(ab._usable(recs, "timed"), [])


class TestNumericsHelpers(unittest.TestCase):
    def test_mcnemar_exact(self):
        self.assertEqual(an.mcnemar_exact(0, 0), 1.0)
        self.assertAlmostEqual(an.mcnemar_exact(0, 5), 2 / 32)
        self.assertAlmostEqual(an.mcnemar_exact(3, 3), 1.0)

    def test_paired_diff_ci(self):
        self.assertEqual(an.paired_diff_ci([1, 0, 1], [1, 0, 1], 0.95), (0.0, 0.0, 0.0))
        point, lo, hi = an.paired_diff_ci([1] * 50 + [0] * 50, [0] * 50 + [0] * 50, 0.95)
        self.assertAlmostEqual(point, 50.0)
        self.assertTrue(lo < 50 < hi)

    def test_decide_hd5(self):
        self.assertEqual(an.decide_hd5((-1, 1), (-1.5, 1.5)), "equivalent")
        self.assertEqual(an.decide_hd5((-5, 1), (-6, 2)), "not established")
        self.assertEqual(an.decide_hd5((4, 8), (3, 9)), "different")
        self.assertTrue(an.decide_hd5((0.5, 2), (0.2, 2.5)).startswith("equivalent within margin"))

    def test_first_divergence(self):
        self.assertIsNone(an.first_divergence([1, 2, 3], [1, 2, 3]))
        self.assertEqual(an.first_divergence([1, 2, 3], [1, 9, 3]), 1)
        self.assertEqual(an.first_divergence([1, 2], [1, 2, 3]), 2)


class TestDataSelection(unittest.TestCase):
    def test_select_files(self):
        arc = ["ARC-Easy/test-00000-of-00001.parquet", "ARC-Easy/validation-00000-of-00001.parquet",
               "ARC-Challenge/test-00000-of-00001.parquet", "README.md"]
        self.assertEqual(select_files(arc, "ARC-Easy", "validation"), ["ARC-Easy/validation-00000-of-00001.parquet"])
        boolq = ["data/train-00000-of-00001.parquet", "data/validation-00000-of-00001.parquet", ".gitattributes"]
        self.assertEqual(select_files(boolq, "default", "train"), ["data/train-00000-of-00001.parquet"])
        self.assertEqual(select_files(["ifeval_input_data.jsonl", "README.md"], "default", "train"),
                         ["ifeval_input_data.jsonl"])
        gsm = ["main/test-00000-of-00001.parquet", "socratic/test-00000-of-00001.parquet"]
        self.assertEqual(select_files(gsm, "main", "test"), ["main/test-00000-of-00001.parquet"])

    def test_sample_indices(self):
        a = sample_indices(100, 10, seed=1, exclude={0, 1, 2})
        self.assertEqual(a, sample_indices(100, 10, seed=1, exclude={0, 1, 2}))
        self.assertFalse({0, 1, 2} & set(a))
        self.assertEqual(len(set(a)), 10)


if __name__ == "__main__":
    unittest.main()
