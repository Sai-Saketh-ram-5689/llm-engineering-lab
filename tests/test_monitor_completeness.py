"""Phase 2H: a monitoring session is complete only if the whole registered design is present (session_end alone is not enough)."""

import json
import tempfile
import unittest
from pathlib import Path

from llmlab.diagnostics import host_scheduling as hs


def session(n_blocks=16, trials_per_block=3, with_end=True, ac_lost_at=None, drop_last_block_end=False):
    plan = [list(c) for _ in range(hs.N_BLOCK_ROUNDS) for c in hs.CONDITIONS]
    recs = [{"type": "session_start", "plan": plan}] + [{"type": "warmup"}] * 3
    idx = 0
    for b in range(n_blocks):
        if ac_lost_at == b:
            recs.append({"type": "ac_power_lost", "block": b})
            break
        recs.append({"type": "block_start", "block": b, "instrumentation": plan[b][0], "companion": plan[b][1]})
        for k in range(trials_per_block):
            recs.append({"type": "trial", "trial_index": idx, "block": b, "k_in_block": k})
            idx += 1
        if not (drop_last_block_end and b == n_blocks - 1):
            recs.append({"type": "block_end", "block": b, "n_trials": trials_per_block})
    if with_end:
        recs.append({"type": "session_end"})
    return recs


class TestCompleteness(unittest.TestCase):
    def check(self, recs, tail=""):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "monitor.jsonl"
            p.write_text("".join(json.dumps(r) + "\n" for r in recs) + tail)
            return hs.monitor_completeness(p)

    def test_full_design_is_complete(self):
        self.assertTrue(self.check(session())["complete"])

    def test_session_end_after_ac_loss_is_not_complete(self):
        res = self.check(session(ac_lost_at=5))  # the monitor's finally-block still writes session_end
        self.assertTrue(res["has_session_end"])
        self.assertFalse(res["complete"])
        self.assertTrue(any("ac_power_lost" in p for p in res["problems"]))

    def test_killed_session_without_terminal_records_is_not_complete(self):
        res = self.check(session(n_blocks=6, with_end=False, drop_last_block_end=True))
        self.assertFalse(res["complete"])
        self.assertFalse(res["has_session_end"])
        self.assertEqual(res["blocks_ended"], 5)

    def test_missing_block_trial_mismatch_and_torn_line_detected(self):
        self.assertFalse(self.check(session(n_blocks=15))["complete"])
        recs = session()
        for r in recs:
            if r.get("type") == "block_end" and r["block"] == 3:
                r["n_trials"] = 99
        self.assertFalse(self.check(recs)["complete"])
        self.assertFalse(self.check(session(), tail='{"type": "trial", "tri')["complete"])

    def test_missing_file_is_incomplete(self):
        self.assertFalse(hs.monitor_completeness(Path("does/not/exist.jsonl"))["complete"])


if __name__ == "__main__":
    unittest.main()
