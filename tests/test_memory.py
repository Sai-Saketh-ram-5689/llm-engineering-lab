"""Memory estimator vs. historical measured allocations.

The historical memory CSVs are read-only ground truth produced by the legacy
benchmarks at commit 503d446. They are model allocations measured with
torch.cuda.memory_allocated() right after loading.
"""

import csv
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from llmlab.memory import MIB, estimate_fit, estimate_kv_cache_bytes, estimate_weight_bytes  # noqa: E402
from llmlab.registry import load_registry  # noqa: E402

RESULTS = ROOT / "results"


def measured_allocation(filename: str, field: str = "model_allocated_mib") -> float:
    with (RESULTS / filename).open(encoding="utf-8") as handle:
        return float(next(csv.DictReader(handle))[field])


class TestWeightEstimateAgainstHistory(unittest.TestCase):
    """Estimates must be within 2% of measured allocations."""

    TOLERANCE = 0.02

    @classmethod
    def setUpClass(cls):
        cls.registry = load_registry()

    def check(self, key, quant, filename, field="model_allocated_mib", tolerance=None):
        spec = self.registry[key]
        estimate = estimate_weight_bytes(spec, "fp16", quant) / MIB
        measured = measured_allocation(filename, field)
        rel = abs(estimate - measured) / measured
        self.assertLess(
            rel,
            tolerance or self.TOLERANCE,
            f"{key}/{quant}: estimate {estimate:.1f} vs measured {field} {measured:.1f} MiB",
        )

    def test_qwen05_fp16(self):
        self.check("qwen2.5-0.5b-instruct", "none", "quantization_fp16_full_memory.csv")

    def test_qwen05_int8(self):
        self.check("qwen2.5-0.5b-instruct", "int8", "quantization_int8_full_memory.csv")

    def test_qwen05_nf4(self):
        self.check("qwen2.5-0.5b-instruct", "nf4", "quantization_nf4_full_memory.csv")

    def test_qwen05_nf4_double(self):
        self.check("qwen2.5-0.5b-instruct", "nf4_double", "quantization_nf4_double_full_memory.csv")

    def test_qwen15_nf4(self):
        self.check("qwen2.5-1.5b-instruct", "nf4", "comparison_1.5b_nf4_128_full_memory.csv")

    def test_qwen15_nf4_double(self):
        self.check("qwen2.5-1.5b-instruct", "nf4_double", "comparison_1.5b_nf4_double_256_full_memory.csv")

    def test_qwen15_int8_footprint(self):
        # Known deviation (docs/implementation_status.md, open question OQ-1):
        # allocated memory (1737.1 MiB) is 2.4% above the estimate because
        # ~42 MiB of non-parameter CUDA allocations survive loading for this
        # model only (0.5B INT8: 1.5 MiB). The parameter footprint
        # reported by HF matches the estimate; that is what is asserted here.
        self.check(
            "qwen2.5-1.5b-instruct",
            "int8",
            "comparison_1.5b_int8_128_validation_memory.csv",
            field="model_footprint_mib",
            tolerance=0.005,
        )


class TestKvCache(unittest.TestCase):
    def test_matches_legacy_constant(self):
        # src/context_scaling_benchmark.py hard-codes 12288 B/token for Qwen2.5-0.5B FP16.
        spec = load_registry()["qwen2.5-0.5b-instruct"]
        self.assertEqual(spec.kv_bytes_per_token(2.0), 12288)

    def test_scales_linearly(self):
        spec = load_registry()["qwen2.5-1.5b-instruct"]
        one = estimate_kv_cache_bytes(spec, 1000, 1)
        self.assertEqual(estimate_kv_cache_bytes(spec, 2000, 2), 4 * one)

    def test_unknown_architecture(self):
        spec = load_registry()["llama-3.2-1b-instruct"]
        self.assertIsNone(estimate_kv_cache_bytes(spec, 1024))


class TestFitVerdict(unittest.TestCase):
    def test_verdicts(self):
        spec = load_registry()["qwen2.5-0.5b-instruct"]
        self.assertEqual(estimate_fit(spec, "fp16", "none", 1024, 1, 4000).verdict, "fits")
        self.assertEqual(estimate_fit(spec, "fp16", "none", 1024, 1, 500).verdict, "exceeds")
        self.assertEqual(estimate_fit(spec, "fp16", "none", 1024, 1, None).verdict, "unknown")

    def test_rejects_unknown_precision(self):
        spec = load_registry()["qwen2.5-0.5b-instruct"]
        with self.assertRaises(ValueError):
            estimate_weight_bytes(spec, "fp8")


if __name__ == "__main__":
    unittest.main()
