"""The pilot execution path, CPU-only and without a model.

All seven pilots failed on 2026-12-23 inside ``_load_items`` (see tests/test_pools_structure.py for the
cause). These tests exercise the rest of the path -- thinking split, record writing and summarisation --
on synthetic generations, so the flow is checked without a GPU and without consuming any pilot or
confirmatory evaluation item.
"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from llmlab.evals import pools
from llmlab.evals.pilot import split_thinking, summarize_run
from llmlab.evals.records import make_record
from llmlab.evals.registry import EvalItem


def Item(item_id: str, task_type: str, gold: str) -> EvalItem:
    return EvalItem(dataset="gsm8k", item_id=item_id, gold=gold, task_type=task_type,
                    messages=[{"role": "user", "content": f"question for {item_id}"}])


class SplitThinkingTest(unittest.TestCase):
    def test_no_thinking_block_expected(self):
        self.assertEqual(split_thinking([1, 2, 3], None), ([], [1, 2, 3], None))

    def test_closed_block_splits_after_the_last_marker(self):
        think, answer, closed = split_thinking([1, 9, 2, 9, 3], 9)
        self.assertEqual((think, answer, closed), ([1, 9, 2, 9], [3], True))

    def test_unclosed_block_leaves_no_answer(self):
        think, answer, closed = split_thinking([1, 2, 3], 9)
        self.assertEqual((think, answer, closed), ([1, 2, 3], [], False))


class SummariseRunTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.run_dir = Path(self._tmp.name)
        (self.run_dir / "run.json").write_text(json.dumps(
            {"model": "qwen3-0.6b", "mode": "non_thinking", "pool": "dev", "revision": "c1899de2"}),
            encoding="utf-8")

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def write_records(self, answers: list[str], status: str = "ok") -> None:
        with (self.run_dir / "gsm8k.jsonl").open("w", encoding="utf-8") as fh:
            for i, answer in enumerate(answers):
                item = Item(f"gsm8k-{i}", "numeric", "42")
                record = make_record(item, answer, "qwen3-0.6b", "c1899de2", {"mode": "non_thinking"})
                record.update({"status": status, "error": None, "sample_pool": "dev",
                               "raw_output_full": answer, "prompt_tokens": 20, "generated_tokens": 10,
                               "thinking_tokens": 0, "answer_tokens": 10, "thinking_closed": None,
                               "thinking_truncated": False, "hit_budget": False, "empty_answer": not answer,
                               "latency_s": 1.5, "peak_vram_mib": 1400.0, "energy_j": 15.0,
                               "energy_method": "nvml", "gpu_temp_max_c": 55, "win_proc_shared_max_mib": 0})
                fh.write(json.dumps(record, default=str) + "\n")

    def test_summary_counts_correct_and_invalid_answers(self):
        self.write_records(["The answer is 42", "The answer is 7", "The answer is 42", ""])
        summary = summarize_run(self.run_dir)
        gsm8k = summary["datasets"]["gsm8k"]
        self.assertEqual(gsm8k["n"], 4)
        self.assertEqual(gsm8k["n_error"], 0)
        self.assertEqual(gsm8k["empty_answer_rate"], 0.25)
        self.assertEqual(gsm8k["latency_s_mean"], 1.5)
        self.assertEqual(gsm8k["peak_vram_mib_max"], 1400.0)
        self.assertAlmostEqual(gsm8k["energy_j_per_generated_token"], 1.5)
        self.assertTrue((self.run_dir / "summary.json").exists())

    def test_errored_records_are_counted_not_dropped(self):
        self.write_records(["", ""], status="error")
        gsm8k = summarize_run(self.run_dir)["datasets"]["gsm8k"]
        self.assertEqual(gsm8k["n"], 2)
        self.assertEqual(gsm8k["n_error"], 2)
        self.assertEqual(gsm8k["invalid_response_rate"], 1.0)

    def test_summary_carries_the_run_metadata(self):
        self.write_records(["The answer is 42"])
        summary = summarize_run(self.run_dir)
        self.assertEqual(summary["run"]["model"], "qwen3-0.6b")
        self.assertEqual(summary["run"]["pool"], "dev")


class DebugPoolTest(unittest.TestCase):
    """Debugging uses the dev pool; the pilot CLI accepts no other non-evaluation pool."""

    def test_the_cli_refuses_the_confirmatory_pool(self):
        import contextlib
        import io

        from llmlab.evals import pilot

        with self.assertRaises(SystemExit) as caught, contextlib.redirect_stderr(io.StringIO()) as err:
            pilot.main(["run", "--model", "qwen3-0.6b", "--pool", "confirmatory"])
        self.assertEqual(caught.exception.code, 2)  # argparse rejects it before anything loads
        self.assertIn("confirmatory", err.getvalue())

    def test_the_library_refuses_the_confirmatory_pool(self):
        with self.assertRaises(pools.PoolError):
            pools.indices("gsm8k", "confirmatory")


if __name__ == "__main__":
    unittest.main()
