"""Registered comparison M1: reserved-pool gate, resume, completeness and analysis (synthetic data only)."""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

from llmlab.confirmatory import model_comparison as mc  # noqa: E402
from llmlab.evals import pilot, pools  # noqa: E402


def rec(item_id, ok, status="ok"):
    o = {"outcome": "correct" if ok else "incorrect"}
    return {"item_id": item_id, "status": status, "scores": {"strict": o, "normalized": o}, "latency_s": 1.0}


class TestGate(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.git("init", "-q")
        (self.root / "p.md").write_text("plan\n", encoding="utf-8")

    def tearDown(self):
        self._tmp.cleanup()

    def git(self, *a):
        subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", *a], cwd=self.root, check=True,
                       capture_output=True)

    def test_untracked_then_committed_then_modified(self):
        with self.assertRaises(mc.NotRegistered):
            mc.check_registered(self.root, ("p.md",))
        self.git("add", "p.md")
        self.git("commit", "-qm", "x")
        self.assertEqual(len(mc.check_registered(self.root, ("p.md",))), 40)
        (self.root / "p.md").write_text("changed plan\n", encoding="utf-8")
        with self.assertRaises(mc.NotRegistered):
            mc.check_registered(self.root, ("p.md",))

    def test_items_are_not_loaded_when_unregistered(self):
        with mock.patch.object(mc, "check_registered", side_effect=mc.NotRegistered("no")):
            with self.assertRaises(mc.NotRegistered):
                mc.load_items("gsm8k")

    def test_general_accessor_still_refuses_the_reserved_pool(self):
        with self.assertRaises(pools.PoolError):
            pools.indices("gsm8k", "confirmatory")

    def test_registered_files_exist(self):
        self.assertEqual([f for f in mc.REGISTERED_FILES if not (ROOT / f).exists()], [])


class TestDesign(unittest.TestCase):
    def test_registered_items_are_disjoint_from_pilot_and_dev(self):
        for key, n in mc.N_ITEMS.items():
            ids = {e["item_id"] for e in mc.registered_entries(key)}
            self.assertEqual(len(ids), n)
            other = pools.manifest(key)["pools"]
            self.assertFalse(ids & {e["item_id"] for p in ("dev", "pilot") for e in other[p]})

    def test_record_ids_match_what_the_runner_writes(self):
        """Regression: the completeness check compared manifest IDs with adapter IDs and never matched."""
        from llmlab.evals.registry import ADAPTERS

        rows = {"gsm8k": {"question": "q", "answer": "#### 1"},
                "boolq": {"question": "q", "passage": "p", "answer": True},
                "arc_easy": {"question": "q", "choices": {"label": ["A", "B"], "text": ["x", "y"]}, "answerKey": "A"}}
        for key in mc.N_ITEMS:
            e, want = mc.registered_entries(key)[0], mc.record_ids(key)[0]
            row = {**rows[key], **({"id": e["item_id"].split(":", 1)[1]} if key == "arc_easy" else {})}
            self.assertEqual(ADAPTERS[key](row, e["index"]).item_id, want)

    def test_launcher_stages(self):
        import run_model_comparison as launcher

        a, b, an = launcher.build_stages()
        self.assertEqual(a.build()[-1], mc.MODEL_A)
        self.assertEqual(b.build()[-1], mc.MODEL_B)
        self.assertTrue(a.gpu and b.gpu and not an.gpu)
        self.assertEqual(an.requires, (a.name, b.name))
        self.assertLess(sum(s.est_min for s in (a, b, an)) + 5, 180)


class TestRun(unittest.TestCase):
    def test_run_uses_registered_settings(self):
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(mc, "check_registered", return_value="c" * 40), \
                mock.patch.object(pilot, "run") as run, mock.patch.object(pilot, "summarize_run"):
            mc.run_model(mc.MODEL_B, Path(tmp))
            args, kw = run.call_args
            self.assertEqual((args[0], args[1], args[3]), (mc.MODEL_B, list(mc.N_ITEMS), False))
            self.assertEqual((kw["quantization"], kw["pool"], kw["items_for"]), ("nf4", "confirmatory", mc.load_items))

    def test_resume_keeps_metadata_and_sets_aside_a_torn_line(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            (d / "run.json").write_text("{}", encoding="utf-8")
            (d / "boolq.jsonl").write_text('{"item_id": "a"}\n{"item_i', encoding="utf-8")
            mc.prepare_resume(d)
            self.assertEqual(mc.read_jsonl(d / "boolq.jsonl"), [{"item_id": "a"}])
            self.assertEqual(len(list(d.glob("run_before_*.json"))), 1)
            self.assertEqual(next(d.glob("*.torn_*.txt")).read_text(encoding="utf-8"), '{"item_i')


class TestAnalysis(unittest.TestCase):
    def write(self, out, model, n_wrong, errors=None):
        """The first ``n_wrong[key]`` items are wrong; ``errors[key]`` further items are generation errors."""
        (out / model).mkdir(parents=True)
        for key in mc.N_ITEMS:
            ids = mc.record_ids(key)
            e = (errors or {}).get(key, 0)
            rows = [rec(i, k >= n_wrong[key], "error" if n_wrong[key] <= k < n_wrong[key] + e else "ok")
                    for k, i in enumerate(ids)]
            (out / model / f"{key}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")

    def test_decisions(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            self.write(out, mc.MODEL_A, {"gsm8k": 80, "boolq": 60, "arc_easy": 20})
            self.write(out, mc.MODEL_B, {"gsm8k": 40, "boolq": 20, "arc_easy": 21})
            r = mc.analyse(out)["primary"]
            self.assertEqual(r["gsm8k"]["decision"], "supported")
            self.assertEqual(r["boolq"]["decision"], "contradicted")
            self.assertEqual(r["arc_easy"]["decision"], "no difference detected")
            self.assertAlmostEqual(r["gsm8k"]["difference_b_minus_a"], 0.2)
            lo, hi = r["gsm8k"]["difference_ci95"]
            self.assertTrue(0 < lo < 0.2 < hi)
            self.assertEqual((r["gsm8k"]["only_a_correct"], r["gsm8k"]["only_b_correct"]), (0, 40))

    def test_too_many_errors_is_not_evaluable(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            same = {"gsm8k": 10, "boolq": 10, "arc_easy": 10}
            self.write(out, mc.MODEL_A, same, {"gsm8k": 50, "boolq": 3})
            self.write(out, mc.MODEL_B, same)
            r = mc.analyse(out)["primary"]
            self.assertEqual(r["gsm8k"]["decision"], "not evaluable")
            self.assertEqual(r["gsm8k"]["p_holm"], 1.0)
            self.assertTrue(r["boolq"]["evaluable"])

    def test_no_interim_analysis(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            self.write(out, mc.MODEL_A, dict.fromkeys(mc.N_ITEMS, 5))
            with self.assertRaisesRegex(RuntimeError, "no interim analysis"):
                mc.analyse(out)
            self.write(out, mc.MODEL_B, dict.fromkeys(mc.N_ITEMS, 5))
            p = out / mc.MODEL_B / "gsm8k.jsonl"
            p.write_text("\n".join(p.read_text(encoding="utf-8").splitlines()[:-1]) + "\n", encoding="utf-8")
            with self.assertRaisesRegex(RuntimeError, "199 of 200"):
                mc.analyse(out)
            self.assertFalse((out / "analysis.json").exists())


if __name__ == "__main__":
    unittest.main()
