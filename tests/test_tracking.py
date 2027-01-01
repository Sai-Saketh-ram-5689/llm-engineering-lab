import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from llmlab.tracking import RunStore, RunStoreError, stable_hash  # noqa: E402


class TestRunStore(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.runs = Path(self.tmp.name)
        self.config = {"name": "t", "seed": 1}
        self.store = RunStore.create("t", self.config, {"git": {"commit": "abc"}}, runs_dir=self.runs)

    def tearDown(self):
        self.tmp.cleanup()

    def test_manifest_is_exclusive(self):
        with self.assertRaises(FileExistsError):
            with self.store.manifest_path.open("x", encoding="utf-8"):
                pass

    def test_append_and_resume_keys(self):
        self.store.append_trial({"trial_key": "a", "status": "success"})
        self.store.append_trial({"trial_key": "b", "status": "oom"})
        self.store.append_trial({"trial_key": "c", "status": "error"})
        self.assertEqual(self.store.completed_keys(), {"a", "b"})
        self.assertEqual(len(self.store.trials()), 3)

    def test_requires_key_and_status(self):
        with self.assertRaises(RunStoreError):
            self.store.append_trial({"status": "success"})

    def test_torn_last_line_tolerated(self):
        self.store.append_trial({"trial_key": "a", "status": "success"})
        with self.store.trials_path.open("a", encoding="utf-8") as handle:
            handle.write('{"trial_key": "b", "sta')
        self.assertEqual([r["trial_key"] for r in self.store.trials()], ["a"])

    def test_resume_rejects_changed_config(self):
        with self.assertRaises(RunStoreError):
            RunStore.open(self.store.run_dir, expected_config={"name": "t", "seed": 2})
        RunStore.open(self.store.run_dir, expected_config=self.config)

    def test_status_history_and_sessions(self):
        self.store.set_status("running")
        self.store.start_session({"git": {"commit": "def"}})
        status = self.store.status()
        self.assertEqual(status["status"], "running")
        self.assertTrue(status["sessions"][0]["git_commit_changed"])

    def test_raw_checksums(self):
        self.store.append_trial({"trial_key": "a", "status": "success"})
        sums = self.store.raw_checksums()
        self.assertIn("manifest.json", sums)
        self.assertIn("trials.jsonl", sums)

    def test_records_are_json_lines(self):
        self.store.append_trial({"trial_key": "a", "status": "success", "x": [1, 2]})
        line = self.store.trials_path.read_text(encoding="utf-8").strip()
        self.assertEqual(json.loads(line)["x"], [1, 2])


class TestStableHash(unittest.TestCase):
    def test_order_independent(self):
        self.assertEqual(stable_hash({"a": 1, "b": 2}), stable_hash({"b": 2, "a": 1}))
        self.assertNotEqual(stable_hash({"a": 1}), stable_hash({"a": 2}))


if __name__ == "__main__":
    unittest.main()
