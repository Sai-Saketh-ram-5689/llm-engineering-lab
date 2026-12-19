"""LoadConfig validation, labels and the attention classifier (no GPU needed)."""

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from llmlab.diagnostics.attention_probe import classify_backend, theory_mib  # noqa: E402
from llmlab.loader import LoadConfig  # noqa: E402


class TestLoadConfig(unittest.TestCase):
    def test_label_unchanged_without_backend(self):
        # Existing run trial keys depend on this label.
        self.assertEqual(LoadConfig().label, "gpu-fp16-none-sdpa")
        self.assertEqual(LoadConfig(quantization="nf4").label, "gpu-fp16-nf4-sdpa")

    def test_label_with_backend(self):
        self.assertEqual(LoadConfig(sdpa_backend="cudnn").label, "gpu-fp16-none-sdpa-cudnn")

    def test_backend_requires_sdpa(self):
        with self.assertRaises(ValueError):
            LoadConfig(attn_implementation="eager", sdpa_backend="cudnn").validate()
        with self.assertRaises(ValueError):
            LoadConfig(sdpa_backend="flash3").validate()
        LoadConfig(sdpa_backend="cudnn").validate()


class TestAttentionClassifier(unittest.TestCase):
    def test_cudnn_name_containing_flash(self):
        names = ["cudnn_generated_fort_native_sdpa_sm80_flash_fprop_wmma_f16_knob_6"]
        self.assertEqual(classify_backend(names), "cudnn")

    def test_efficient(self):
        self.assertEqual(classify_backend(["_Z39fmha_cutlassF_f16_aligned_64x64_rf_sm80"]), "efficient")

    def test_math_precision(self):
        fp32 = ["ampere_sgemm_128x128_nn", "_ZN43_GLOBAL__N__SoftMax_cu_softmax_warp_forwardIfffLi10ELb0"]
        fp16 = ["ampere_fp16_s16816gemm_fp16_64x64", "softmax_warp_forwardIN3c104HalfES2_fLi10"]
        eager = ["ampere_sgemm_128x128_nn", "softmax_warp_forwardIN3c104HalfEffLi10ELb0"]
        self.assertEqual(classify_backend(fp32), "math (fp32 GEMMs)")
        self.assertEqual(classify_backend(fp16), "math (fp16 GEMMs)")
        self.assertEqual(classify_backend(eager), "unfused (fp16 scores, fp32 softmax output)")

    def test_theory_quadratic_math_linear_fused(self):
        a = theory_mib(2048, "enable_gqa", "none_causal", "math", True)["total"]
        b = theory_mib(4096, "enable_gqa", "none_causal", "math", True)["total"]
        self.assertAlmostEqual(b / a, 4.0, delta=0.1)
        c = theory_mib(2048, "enable_gqa", "none_causal", "fused", False)["total"]
        d = theory_mib(4096, "enable_gqa", "none_causal", "fused", False)["total"]
        self.assertAlmostEqual(d / c, 2.0, delta=0.01)
        # FP32 upcast doubles the score matrices.
        half = theory_mib(4096, "enable_gqa", "none_causal", "math", False)
        full = theory_mib(4096, "enable_gqa", "none_causal", "math", True)
        self.assertAlmostEqual(full["scores"] / half["scores"], 2.0)


if __name__ == "__main__":
    unittest.main()
