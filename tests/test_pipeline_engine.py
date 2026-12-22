"""Regression tests for the research pipeline engine (2026-12-22 reliability audit)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from llmlab.pipeline_engine import Engine, Stage

ROOT = Path(__file__).resolve().parent.parent


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.log = self.root / "pipeline_log.jsonl"

    def tearDown(self):
        self.tmp.cleanup()

    def events(self):
        return [json.loads(l) for l in self.log.read_text().splitlines()]

    def engine(self, runner, gate=lambda n: True, launch="L1"):
        return Engine(self.log, self.root / "stages", runner, gate, launch_id=launch)

    def out_stage(self, name, fname, **kw):
        path = self.root / fname
        return Stage(name, lambda: ["make", name], lambda: (path.exists(), str(path)), **kw), path


class TestEngine(Base):
    def test_exit_zero_with_missing_output_is_a_failure(self):
        st, _ = self.out_stage("an", "out.json")
        res = self.engine(lambda cmd: (0, "ok")).run([st])
        self.assertEqual(res["status"], "complete_with_unresolved_failures")
        self.assertIn("an", res["unresolved"])
        self.assertIn("outputs missing", res["unresolved"]["an"])

    def test_failed_analysis_stays_visible_and_pipeline_continues_then_flags(self):
        bad, _ = self.out_stage("an_2C", "c.json")
        good, gpath = self.out_stage("collect", "g.json", fatal=True)

        def runner(cmd):
            if cmd[1] == "collect":
                gpath.write_text("{}")
                return 0, "collected"
            return 1, "KeyError: 'practical'"

        res = self.engine(runner).run([bad, good])
        kinds = [e["event"] for e in self.events()]
        self.assertIn("stage_failed", kinds)
        self.assertEqual(res["status"], "complete_with_unresolved_failures")
        self.assertEqual(self.events()[-1]["event"], "pipeline_end")
        self.assertIn("an_2C", self.events()[-1]["unresolved"])

    def test_fatal_failure_writes_pipeline_stopped_and_halts(self):
        fatal, _ = self.out_stage("collect", "g.json", fatal=True)
        later, _ = self.out_stage("later", "l.json")
        res = self.engine(lambda cmd: (3221225477, "crash")).run([fatal, later])
        self.assertEqual(res["status"], "stopped")
        ev = self.events()
        self.assertEqual(ev[-1]["event"], "pipeline_stopped")
        self.assertEqual(ev[-1]["stage"], "collect")
        self.assertFalse(any(e.get("stage") == "later" and e["event"] == "stage_start" for e in ev))

    def test_native_crash_with_valid_outputs_is_visible_warning_not_hidden(self):
        st, path = self.out_stage("collect", "g.json", fatal=True)

        def runner(cmd):
            path.write_text("{}")
            return 3221225477, "crash after completion"

        res = self.engine(runner).run([st])
        self.assertEqual(res["status"], "complete_with_warnings")
        self.assertIn("0xc0000005", self.events()[-1]["warnings"]["collect"])
        self.assertIn("stage_exit_nonzero_with_valid_outputs", [e["event"] for e in self.events()])

    def test_verified_stages_are_skipped_and_logs_are_preserved_on_relaunch(self):
        st, path = self.out_stage("an", "a.json")
        path.write_text("{}")
        calls = []
        self.engine(lambda c: calls.append(c) or (0, ""), launch="L1").run([st])
        before = self.log.read_text()
        self.engine(lambda c: calls.append(c) or (0, ""), launch="L2").run([st])
        self.assertEqual(calls, [])  # never re-run
        self.assertTrue(self.log.read_text().startswith(before))  # append-only
        self.assertEqual({e["launch"] for e in self.events()}, {"L1", "L2"})
        self.assertGreater(self.events()[-2]["event"] == "stage_skip_verified" and 1, 0)

    def test_failed_stage_is_retried_on_relaunch_and_each_launch_keeps_its_own_output_log(self):
        st, path = self.out_stage("an", "a.json")
        self.engine(lambda c: (1, "first failure"), launch="L1").run([st])

        def fixed(cmd):
            path.write_text("{}")
            return 0, "fixed"

        res = self.engine(fixed, launch="L2").run([st])
        self.assertEqual(res["status"], "complete")
        self.assertEqual(sorted(p.name for p in (self.root / "stages").iterdir()), ["L1_an.log", "L2_an.log"])

    def test_dependency_not_verified_skips_dependent_stage(self):
        a, _ = self.out_stage("collect", "g.json")
        b, _ = self.out_stage("analyse", "x.json", needs=("collect",))
        res = self.engine(lambda c: (1, "x")).run([a, b])
        self.assertIn("dependency not verified", res["unresolved"]["analyse"])

    def test_gate_failure_stops_before_gpu_stage_runs(self):
        st, _ = self.out_stage("collect", "g.json", fatal=True, gpu=True)
        calls = []
        res = self.engine(lambda c: calls.append(c) or (0, ""), gate=lambda n: False).run([st])
        self.assertEqual(res["status"], "stopped")
        self.assertEqual(calls, [])
        self.assertEqual(self.events()[-1]["event"], "pipeline_stopped")


HOLD = ("import sys,time,pathlib\nfrom llmlab.benchlock import acquire\nl=acquire('p',name='pipeline')\n"
        "pathlib.Path(sys.argv[1]).write_text('r')\ntime.sleep(60)\n")


class TestPipelineLock(unittest.TestCase):
    def test_second_pipeline_cannot_overlap_but_benchmark_lock_is_independent(self):
        import psutil

        from llmlab.benchlock import BenchmarkLockError, acquire

        with tempfile.TemporaryDirectory() as tmp:
            env = {**os.environ, "LLMLAB_BENCH_LOCK_DIR": tmp}
            ready = Path(tmp) / "ready"
            p = subprocess.Popen([sys.executable, "-c", HOLD, str(ready)], env=env, cwd=ROOT)
            try:
                for _ in range(100):
                    if ready.exists():
                        break
                    import time

                    time.sleep(0.1)
                self.assertTrue(ready.exists())
                os.environ["LLMLAB_BENCH_LOCK_DIR"] = tmp
                with self.assertRaises(BenchmarkLockError) as ctx:
                    acquire("second", name="pipeline")
                self.assertIn("pipeline is already active", str(ctx.exception))
                acquire("bench").release()  # the benchmark lock is a different lock
            finally:
                os.environ.pop("LLMLAB_BENCH_LOCK_DIR", None)
                try:
                    parent = psutil.Process(p.pid)
                    for c in parent.children(recursive=True) + [parent]:
                        c.kill()
                        c.wait(10)
                except psutil.Error:
                    pass


if __name__ == "__main__":
    unittest.main()
