"""Structural pool verification, and the safeguards it must not weaken.

Two defects from the overnight run of 2026-12-23 are pinned here:

1. ``scripts/freeze_pools.py`` verified pool sizes through ``pools.indices``, which refuses the reserved
   confirmatory pool by design, so verification could never pass. Structural verification must validate
   the frozen manifests -- the confirmatory allocation included -- without handing any confirmatory item
   to an evaluation runner.
2. That script wrote its report *into* the manifest directory, and ``pools.all_entries`` globbed every
   ``*.json`` there, so ``pools.verify_all`` raised ``KeyError: 'pools'`` and all seven pilot
   evaluations failed. A non-manifest file in the directory must be ignored.
"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from llmlab.evals import pools


def _rows(n: int, prefix: str = "q") -> list[dict]:
    return [{"id": f"{prefix}{i}", "question": f"{prefix} question {i}"} for i in range(n)]


class PoolStructureTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self._tmp.name)
        self.rows = _rows(pools.required_total() + 10)
        pools.freeze("gsm8k", self.rows, "test", "rev1", ["f:abc"], samples_dir=self.dir)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    # ---------------------------------------------------------------- safeguards preserved
    def test_indices_still_refuses_the_confirmatory_pool(self):
        with self.assertRaises(pools.PoolError):
            pools.indices("gsm8k", "confirmatory", samples_dir=self.dir)
        self.assertEqual(len(pools.indices("gsm8k", "dev", samples_dir=self.dir)), 20)
        self.assertEqual(len(pools.indices("gsm8k", "pilot", samples_dir=self.dir)), 50)

    def test_structural_verification_counts_the_reserved_pool_without_indices(self):
        report = pools.verify_structure(["gsm8k"], samples_dir=self.dir)
        self.assertTrue(report["all_ok"], report["problems"])
        counts = report["datasets"]["gsm8k"]["pool_counts"]
        self.assertEqual(counts, {"dev": 20, "pilot": 50, "confirmatory": 300})
        self.assertTrue(report["datasets"]["gsm8k"]["confirmatory_reserved"])
        # A digest, not the items: nothing an evaluation runner could consume.
        digests = report["datasets"]["gsm8k"]["pool_digests"]
        self.assertEqual(len(digests["confirmatory"]), 20)
        self.assertNotIn("indices", json.dumps(report["datasets"]["gsm8k"]))

    def test_reserved_overlap_reports_a_count_only(self):
        reserved_ids = [e["item_id"] for e in pools.manifest("gsm8k", self.dir)["pools"]["confirmatory"][:3]]
        self.assertEqual(pools.reserved_overlap("gsm8k", reserved_ids, samples_dir=self.dir), 3)
        dev_ids = [e["item_id"] for e in pools.manifest("gsm8k", self.dir)["pools"]["dev"]]
        self.assertEqual(pools.reserved_overlap("gsm8k", dev_ids, samples_dir=self.dir), 0)

    # ---------------------------------------------------------------- the pilot-breaking glob
    def test_a_report_file_beside_the_manifests_is_ignored(self):
        (self.dir / "pool_verification.json").write_text(json.dumps({"all_ok": False, "problems": ["x"]}),
                                                         encoding="utf-8")
        entries = pools.all_entries(self.dir)  # used to raise KeyError: 'pools'
        self.assertEqual(len(entries), pools.required_total())
        self.assertTrue(pools.verify_all(self.dir)["ok"])
        report = pools.verify_structure(["gsm8k"], samples_dir=self.dir)
        self.assertEqual(report["files_ignored"], ["pool_verification.json"])
        self.assertTrue(report["all_ok"], report["problems"])

    def test_a_broken_manifest_is_an_error_not_a_silent_skip(self):
        (self.dir / "boolq.json").write_text(json.dumps({"dataset": "boolq", "split": "validation"}), encoding="utf-8")
        with self.assertRaises(pools.PoolError):
            pools.all_entries(self.dir)

    def test_unreadable_pool_file_is_an_error(self):
        (self.dir / "truncated.json").write_text("{not json", encoding="utf-8")
        with self.assertRaises(pools.PoolError):
            pools.iter_manifests(self.dir)

    # ---------------------------------------------------------------- what verification must catch
    def test_wrong_pool_size_is_reported(self):
        saved = json.loads((self.dir / "gsm8k.json").read_text(encoding="utf-8"))
        saved["pools"]["pilot"] = saved["pools"]["pilot"][:-1]
        (self.dir / "gsm8k.json").write_text(json.dumps(saved), encoding="utf-8")
        report = pools.verify_structure(["gsm8k"], samples_dir=self.dir)
        self.assertFalse(report["all_ok"])
        self.assertTrue(any("49 items, expected 50" in p for p in report["problems"]), report["problems"])

    def test_overlap_between_pools_is_reported(self):
        saved = json.loads((self.dir / "gsm8k.json").read_text(encoding="utf-8"))
        saved["pools"]["pilot"][0] = saved["pools"]["confirmatory"][0]
        (self.dir / "gsm8k.json").write_text(json.dumps(saved), encoding="utf-8")
        report = pools.verify_structure(["gsm8k"], samples_dir=self.dir)
        self.assertFalse(report["all_ok"])
        self.assertTrue(any("shared indices" in p for p in report["problems"]), report["problems"])

    def test_duplicate_index_within_a_pool_is_reported(self):
        saved = json.loads((self.dir / "gsm8k.json").read_text(encoding="utf-8"))
        saved["pools"]["dev"][1] = saved["pools"]["dev"][0]
        (self.dir / "gsm8k.json").write_text(json.dumps(saved), encoding="utf-8")
        report = pools.verify_structure(["gsm8k"], samples_dir=self.dir)
        self.assertFalse(report["all_ok"])
        self.assertTrue(any("duplicate indices" in p for p in report["problems"]), report["problems"])

    def test_index_outside_the_split_is_reported(self):
        saved = json.loads((self.dir / "gsm8k.json").read_text(encoding="utf-8"))
        saved["pools"]["dev"][0]["index"] = saved["n_total"] + 5
        (self.dir / "gsm8k.json").write_text(json.dumps(saved), encoding="utf-8")
        report = pools.verify_structure(["gsm8k"], samples_dir=self.dir)
        self.assertFalse(report["all_ok"])
        self.assertTrue(any("outside the split" in p for p in report["problems"]), report["problems"])

    def test_seed_and_revision_mismatch_are_reported(self):
        saved = json.loads((self.dir / "gsm8k.json").read_text(encoding="utf-8"))
        saved["seed"] = 1
        (self.dir / "gsm8k.json").write_text(json.dumps(saved), encoding="utf-8")
        report = pools.verify_structure(["gsm8k"], samples_dir=self.dir,
                                        expected={"gsm8k": {"revision": "rev2", "split": "test"}})
        self.assertFalse(report["all_ok"])
        joined = " ".join(report["problems"])
        self.assertIn("seed 1", joined)
        self.assertIn("!= fetched 'rev2'", joined)

    def test_file_checksum_mismatch_is_reported(self):
        report = pools.verify_structure(["gsm8k"], samples_dir=self.dir,
                                        expected={"gsm8k": {"file_sha256": ["f:different"]}})
        self.assertFalse(report["all_ok"])
        self.assertTrue(any("file checksums differ" in p for p in report["problems"]), report["problems"])

    def test_missing_manifest_is_reported_not_raised(self):
        report = pools.verify_structure(["gsm8k", "boolq"], samples_dir=self.dir)
        self.assertFalse(report["all_ok"])
        self.assertTrue(any("boolq: boolq: no frozen allocation" in p for p in report["problems"]),
                        report["problems"])

    def test_freeze_refuses_changed_source_data(self):
        with self.assertRaises(pools.PoolError):
            pools.freeze("gsm8k", _rows(pools.required_total() + 11), "test", "rev1", samples_dir=self.dir)

    # ---------------------------------------------------------------- attention-backend pool
    def test_attention_pool_sharing_an_evaluation_split_is_reported(self):
        boolq_rows = [{"id": f"b{i}", "question": f"q{i}", "passage": f"passage {i}"}
                      for i in range(pools.required_total() + 10)]
        pools.freeze("boolq", boolq_rows, "validation", "rev1", samples_dir=self.dir)
        shared = pools.manifest("boolq", self.dir)["pools"]["dev"][0]
        pools.write_attention_pool(
            [{"dataset": "boolq", "split": "validation", "index": shared["index"],
              "fingerprint": shared["fingerprint"], "passage": shared["passage"]}],
            {"seeds": {}}, samples_dir=self.dir)
        report = pools.verify_structure(["gsm8k", "boolq"], samples_dir=self.dir)
        self.assertFalse(report["all_ok"])
        joined = " ".join(report["problems"])
        self.assertIn("draws from an evaluation split", joined)
        self.assertIn("BoolQ passages", joined)
        self.assertEqual(report["attention_backend"]["shared_boolq_passages"], 1)

    def test_clean_attention_pool_passes(self):
        boolq_rows = [{"id": f"b{i}", "question": f"q{i}", "passage": f"passage {i}"}
                      for i in range(pools.required_total() + 10)]
        pools.freeze("boolq", boolq_rows, "validation", "rev1", samples_dir=self.dir)
        pools.write_attention_pool(
            [{"dataset": "boolq", "split": "train", "index": 0, "fingerprint": "f" * 20,
              "passage": pools.passage_hash("a passage that is in no evaluation pool")}],
            {"seeds": {"documents": 1}}, samples_dir=self.dir)
        report = pools.verify_structure(["gsm8k", "boolq"], samples_dir=self.dir)
        self.assertTrue(report["all_ok"], report["problems"])
        self.assertEqual(report["attention_backend"]["sources"], ["boolq/train"])
        self.assertEqual(report["attention_backend"]["shared_boolq_passages"], 0)


if __name__ == "__main__":
    unittest.main()
