"""Regression tests: native subprocess failure handling and partial-output recovery for the 2D-F study."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from llmlab.confirmatory import guarded_collect as gc

CRASH = 0xC0000005


def write_raw(run_dir: Path, records: list[dict], torn_tail: str = "") -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    text = "".join(json.dumps(r) + "\n" for r in records) + torn_tail
    (run_dir / "raw.jsonl").write_text(text, encoding="utf-8")


def complete_records(n_blocks=4):
    out = [{"type": "session_start"}]
    for b in range(n_blocks):
        out += [{"type": "block_start", "block": b}, {"type": "timed", "block": b}, {"type": "block_end", "block": b}]
    return out + [{"type": "post_complete"}, {"type": "session_end", "status": "complete"}]


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()


class TestClassification(Base):
    def test_complete_partial_ac_and_torn_line(self):
        write_raw(self.root / "a", complete_records())
        self.assertEqual(gc.classify_run(self.root / "a")["status"], "complete")
        write_raw(self.root / "b", complete_records()[:6], torn_tail='{"type": "timed", "blo')
        info = gc.classify_run(self.root / "b")
        self.assertEqual(info["status"], "incomplete")
        self.assertEqual(info["unparsable_lines"], 1)  # the torn tail is counted, not fatal
        self.assertEqual(info["blocks_done"], [0])
        write_raw(self.root / "c", [{"type": "session_start"}, {"type": "session_end", "status": "stopped_ac_power_lost"}])
        self.assertEqual(gc.classify_run(self.root / "c")["status"], "stopped_ac_power_lost")

    def test_exit_code_descriptions(self):
        self.assertTrue(gc.exit_description(CRASH)["native_crash"])
        self.assertTrue(gc.exit_description(-1073741819)["native_crash"])  # signed form of 0xC0000005
        self.assertFalse(gc.exit_description(0)["native_crash"])
        self.assertFalse(gc.exit_description(1)["native_crash"])


class TestGuardedCollect(Base):
    def runner_factory(self, plan):
        """plan: list of (exit_code, records_to_write); the first call creates the run directory."""
        calls = []

        def runner(cmd):
            i = len(calls)
            calls.append(cmd)
            code, records = plan[i]
            target = Path(cmd[cmd.index("--resume") + 1]) if "--resume" in cmd else self.root / "20261222T000000Z"
            write_raw(target, records)
            return code, "out"

        return runner, calls

    def test_native_crash_after_complete_is_success_and_flagged(self):
        runner, calls = self.runner_factory([(CRASH, complete_records())])
        res = gc.guarded_collect(runner=runner, out_root=self.root)
        self.assertEqual(res["status"], "complete")
        self.assertTrue(res["exit_crash_after_complete"])
        self.assertEqual(len(calls), 1)  # no pointless re-run of a finished study
        log = (Path(res["run_dir"]) / "guard_attempts.jsonl").read_text().splitlines()
        self.assertEqual(json.loads(log[0])["hex"], "0xc0000005")

    def test_mid_study_native_crash_resumes_from_checkpoint_and_keeps_observations(self):
        partial = complete_records()[:6]
        runner, calls = self.runner_factory([(CRASH, partial), (0, complete_records())])
        res = gc.guarded_collect(runner=runner, out_root=self.root)
        self.assertEqual(res["status"], "complete")
        self.assertIn("--resume", calls[1])
        self.assertEqual(len(res["attempts"]), 2)

    def test_crash_without_progress_is_not_repeated(self):
        runner, calls = self.runner_factory([(CRASH, [{"type": "session_start"}]), (CRASH, [{"type": "session_start"}])])
        first = gc.guarded_collect(runner=runner, out_root=self.root)  # attempt 0 wrote 1 record: progress from 0
        self.assertLessEqual(len(calls), gc.MAX_ATTEMPTS)
        self.assertEqual(first["status"], "incomplete")
        runner2, calls2 = self.runner_factory([(CRASH, [{"type": "session_start"}])] * 3)
        res = gc.guarded_collect(resume=Path(first["run_dir"]), runner=runner2, out_root=self.root)
        self.assertEqual(res["status"], "incomplete")
        self.assertEqual(len(calls2), 1)  # resumed once, no new records, stopped

    def test_ac_power_stop_is_not_retried(self):
        stopped = [{"type": "session_start"}, {"type": "session_end", "status": "stopped_ac_power_lost"}]
        runner, calls = self.runner_factory([(6, stopped), (0, complete_records())])
        res = gc.guarded_collect(runner=runner, out_root=self.root)
        self.assertEqual(res["status"], "stopped_ac_power_lost")
        self.assertEqual(len(calls), 1)

    def test_ordinary_failure_is_not_retried(self):
        runner, calls = self.runner_factory([(1, complete_records()[:4]), (0, complete_records())])
        res = gc.guarded_collect(runner=runner, out_root=self.root)
        self.assertEqual(res["status"], "incomplete")
        self.assertEqual(len(calls), 1)


if __name__ == "__main__":
    unittest.main()
