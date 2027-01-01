"""Regression tests for the benchmark lock, run quarantine and interrupted-run recovery (2E incident)."""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

HOLDER = (
    "import sys,time,pathlib\n"
    "from llmlab.benchlock import acquire\n"
    "l=acquire('holder'); pathlib.Path(sys.argv[1]).write_text('ready')\n"
    "time.sleep(60)\n"
)
TRY = (
    "import sys\n"
    "from llmlab.benchlock import acquire, BenchmarkLockError\n"
    "try:\n"
    "    l=acquire('second'); print('ACQUIRED inherited=%s' % l.inherited); l.release()\n"
    "except BenchmarkLockError as e:\n"
    "    print('BLOCKED', e); sys.exit(7)\n"
)


class LockTestCase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name) / "lock"
        self.env = {k: v for k, v in os.environ.items() if k != "LLMLAB_BENCH_LOCK_TOKEN"}
        self.env["LLMLAB_BENCH_LOCK_DIR"] = str(self.dir)
        self.procs = []

    def tearDown(self):
        import psutil

        for p in self.procs:  # the venv launcher can sit between Popen and the real interpreter
            try:
                parent = psutil.Process(p.pid)
                for proc in parent.children(recursive=True) + [parent]:
                    proc.kill()
                    proc.wait(10)
            except psutil.Error:
                pass
        self.tmp.cleanup()

    def start_holder(self):
        ready = Path(self.tmp.name) / "ready"
        p = subprocess.Popen([sys.executable, "-c", HOLDER, str(ready)], env=self.env, cwd=ROOT)
        self.procs.append(p)
        for _ in range(100):
            if ready.exists():
                return p
            time.sleep(0.1)
        self.fail("holder did not acquire the lock")

    def try_second(self, env=None):
        return subprocess.run([sys.executable, "-c", TRY], env=env or self.env, cwd=ROOT,
                              capture_output=True, text=True, timeout=60)


class TestConcurrentLaunch(LockTestCase):
    def test_second_launch_is_blocked_with_clear_error(self):
        self.start_holder()
        owner_pid = json.loads((self.dir / "owner.json").read_text())["pid"]  # the venv launcher may add a pid
        r = self.try_second()
        self.assertEqual(r.returncode, 7)
        self.assertIn("Another benchmark is already active", r.stdout)
        self.assertIn(f"pid {owner_pid}", r.stdout)

    def test_stolen_token_from_unrelated_shell_does_not_bypass(self):
        self.start_holder()
        token = json.loads((self.dir / "owner.json").read_text())["token"]
        r = self.try_second({**self.env, "LLMLAB_BENCH_LOCK_TOKEN": token})
        self.assertEqual(r.returncode, 7)

    def test_runner_child_is_permitted(self):
        from llmlab.benchlock import acquire

        os.environ["LLMLAB_BENCH_LOCK_DIR"] = str(self.dir)
        try:
            lock = acquire("runner")
            child_env = {**self.env, "LLMLAB_BENCH_LOCK_TOKEN": os.environ["LLMLAB_BENCH_LOCK_TOKEN"]}
            r = self.try_second(child_env)
            self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
            self.assertIn("inherited=True", r.stdout)
            lock.release()
        finally:
            os.environ.pop("LLMLAB_BENCH_LOCK_DIR", None)


class TestLockCleanup(LockTestCase):
    def test_release_allows_reacquire_and_removes_owner(self):
        from llmlab.benchlock import acquire

        os.environ["LLMLAB_BENCH_LOCK_DIR"] = str(self.dir)
        try:
            lock = acquire("a")
            self.assertTrue((self.dir / "owner.json").exists())
            lock.release()
            self.assertFalse((self.dir / "owner.json").exists())
            acquire("b").release()
        finally:
            os.environ.pop("LLMLAB_BENCH_LOCK_DIR", None)

    def test_killed_owner_leaves_no_stale_lock(self):
        import psutil

        self.start_holder()
        owner = psutil.Process(json.loads((self.dir / "owner.json").read_text())["pid"])
        owner.kill()
        owner.wait(10)
        self.assertTrue((self.dir / "owner.json").exists())  # stale details remain on disk
        r = self.try_second()
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("inherited=False", r.stdout)


class TestInterruptedRecoveryAndQuarantine(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.runs = Path(self.tmp.name)
        self.qfile = self.runs / "quarantine.json"
        os.environ["LLMLAB_QUARANTINE_FILE"] = str(self.qfile)

    def tearDown(self):
        os.environ.pop("LLMLAB_QUARANTINE_FILE", None)
        self.tmp.cleanup()

    def make_run(self, name="exp"):
        from llmlab.tracking import RunStore

        return RunStore.create(name, {"name": name}, {}, runs_dir=self.runs)

    def test_resume_preserves_original_bytes_as_prefix(self):
        from llmlab.tracking import RunStore

        store = self.make_run()
        store.append_trial({"trial_key": "a", "status": "success"})
        store.set_status("aborted_preflight", error="AC power lost")
        before = store.trials_path.read_bytes()
        resumed = RunStore.open(store.run_dir, expected_config={"name": "exp"})
        resumed.append_trial({"trial_key": "b", "status": "success"})
        after = resumed.trials_path.read_bytes()
        self.assertTrue(after.startswith(before))
        self.assertEqual(len(after.splitlines()), 2)
        self.assertEqual(resumed.completed_keys(), {"a", "b"})

    def test_quarantined_run_cannot_be_resumed_or_analysed(self):
        from llmlab.confirmatory.kv_cache import load_measured
        from llmlab.tracking import RunStore, RunStoreError

        store = self.make_run()
        self.qfile.write_text(json.dumps({"quarantined": {store.run_dir.name: {"reason": "overlap"}}}))
        with self.assertRaises(RunStoreError):
            RunStore.open(store.run_dir)
        with self.assertRaises(RuntimeError):
            load_measured([store.run_dir])

    def test_runner_never_selects_quarantined_run(self):
        spec = importlib.util.spec_from_file_location("seq", ROOT / "scripts" / "run_confirmatory_sequence.py")
        seq = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(seq)
        seq.RUNS = self.runs
        cfg = self.runs / "cfg.yaml"
        cfg.write_text("name: exp\n")
        seq.ROOT = self.runs
        good = self.make_run("exp")
        time.sleep(1.1)  # later timestamp sorts last
        bad = self.make_run("exp")
        self.qfile.write_text(json.dumps({"quarantined": {bad.run_dir.name: {"reason": "overlap"}}}))
        found, _ = seq.run_dir_for("cfg.yaml")
        self.assertEqual(found, good.run_dir)


if __name__ == "__main__":
    unittest.main()
