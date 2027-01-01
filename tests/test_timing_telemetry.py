import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from llmlab.telemetry import Sample, decode_throttle_reasons, summarize_window  # noqa: E402
from llmlab.timing import TimingStreamer, token_metrics  # noqa: E402


class TestTokenMetrics(unittest.TestCase):
    def test_basic(self):
        # start=0, tokens at 0.1, 0.15, 0.20, 0.25; end=0.26
        m = token_metrics(0.0, 0.26, [0.1, 0.15, 0.20, 0.25], input_tokens=100)
        self.assertAlmostEqual(m["ttft_ms"], 100.0)
        self.assertAlmostEqual(m["decode_ms"], 150.0)
        self.assertAlmostEqual(m["tpot_ms"], 50.0)
        self.assertAlmostEqual(m["prefill_tokens_per_s"], 1000.0)
        self.assertAlmostEqual(m["decode_tokens_per_s"], 20.0)
        self.assertEqual(len(m["itl_ms"]), 3)
        self.assertAlmostEqual(m["e2e_output_tokens_per_s"], 4 / 0.26)

    def test_batch_scales_throughput(self):
        m1 = token_metrics(0.0, 1.0, [0.5, 1.0], 10, batch_size=1)
        m4 = token_metrics(0.0, 1.0, [0.5, 1.0], 10, batch_size=4)
        self.assertAlmostEqual(m4["e2e_output_tokens_per_s"], 4 * m1["e2e_output_tokens_per_s"])

    def test_single_token(self):
        m = token_metrics(0.0, 0.2, [0.1], 10)
        self.assertIsNone(m["tpot_ms"])
        self.assertEqual(m["itl_ms"], [])

    def test_no_tokens(self):
        self.assertIsNone(token_metrics(0.0, 0.2, [], 10)["ttft_ms"])

    def test_streamer_skips_prompt(self):
        streamer = TimingStreamer()
        streamer.put("prompt")
        streamer.put("tok1")
        streamer.put("tok2")
        streamer.end()
        self.assertEqual(len(streamer.timestamps), 2)


class TestTelemetryWindow(unittest.TestCase):
    def samples(self):
        return [
            Sample(t=float(t), wall=float(t), gpu_util_pct=50.0 + t, power_w=10.0,
                   temperature_c=60.0 + t, throttle_mask=0x4 if t == 2 else 0)
            for t in range(5)
        ]

    def test_window_selection(self):
        stats = summarize_window(self.samples(), 1.0, 3.0)
        self.assertEqual(stats["telemetry_samples"], 3)
        self.assertAlmostEqual(stats["gpu_util_mean_pct"], 52.0)
        self.assertEqual(stats["gpu_temp_max_c"], 63.0)
        self.assertEqual(stats["gpu_throttle_reasons"], ["sw_power_cap"])

    def test_energy_integration(self):
        stats = summarize_window(self.samples(), 0.0, 4.0)
        self.assertAlmostEqual(stats["gpu_energy_j"], 40.0)
        self.assertEqual(stats["energy_method"], "integrated_power")

    def test_energy_counter_preferred(self):
        stats = summarize_window(self.samples(), 0.0, 4.0, 1000, 3500)
        self.assertAlmostEqual(stats["gpu_energy_j"], 2.5)
        self.assertEqual(stats["energy_method"], "nvml_energy_counter")

    def test_empty_window(self):
        stats = summarize_window(self.samples(), 10.0, 11.0)
        self.assertEqual(stats["telemetry_samples"], 0)
        self.assertIsNone(stats["gpu_energy_j"])

    def test_decode_reasons(self):
        self.assertEqual(decode_throttle_reasons(0x1 | 0x40), ["gpu_idle", "hw_thermal_slowdown"])
        self.assertEqual(decode_throttle_reasons(0), [])


if __name__ == "__main__":
    unittest.main()
