"""Boxed-answer scoring, post-hoc rescoring, the spill limit and the pilot figures (synthetic data only)."""

import hashlib
import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from llmlab.evals import extract as ex  # noqa: E402
from llmlab.evals import pilot  # noqa: E402

LABELS = ["A", "B", "C", "D"]


def choice(text):
    return ex.extract_choice_normalized(text, LABELS)


class TestBoxed(unittest.TestCase):
    def test_choice_forms(self):
        for box in (r"\boxed{B}", r"\boxed{\text{B}}", r"\boxed{(B)}", r"\boxed{\mathbf{B}}",
                    r"\boxed{\text{B. Loss of habitat}}", r"$$\boxed{ B }$$"):
            e = choice("Option A: no.\nOption C: no.\n" + box)
            self.assertEqual((e.value, e.status), ("B", "ok"), box)

    def test_box_settles_discussed_options(self):
        text = "Option A is wrong. Option C is wrong.\n\n$$\n\\boxed{D}\n$$"
        self.assertEqual(ex.score("multiple_choice", text, "D", LABELS)["normalized"]["outcome"], ex.CORRECT)
        self.assertEqual(ex.score("multiple_choice", text, "A", LABELS)["normalized"]["outcome"], ex.INCORRECT)

    def test_strict_is_unchanged(self):
        self.assertEqual(ex.extract_choice_strict(r"So: \boxed{B}", LABELS).status, "no_answer")
        self.assertEqual(ex.extract_number_strict(r"So: \boxed{42}").status, "no_answer")

    def test_conflicting_boxes_ambiguous_and_repeats_ok(self):
        self.assertEqual(choice(r"\boxed{A} or \boxed{B}").status, "ambiguous")
        self.assertEqual(choice(r"\boxed{A} so \boxed{A}").value, "A")

    def test_unreadable_or_unclosed_box_falls_through(self):
        self.assertEqual(choice(r"The answer is C because \boxed{habitat}").value, "C")
        self.assertEqual(choice(r"\boxed{B").status, "no_answer")
        self.assertEqual(choice(r"\boxed{E}").status, "no_answer")

    def test_numbers(self):
        for box, gold in ((r"\boxed{42}", "42"), (r"\boxed{\$1,200}", "1200"), (r"\boxed{1{,}200}", "1200"),
                          (r"\boxed{18 \text{ dollars}}", "18"), (r"\boxed{\frac{3}{4}}", "0.75"),
                          (r"\boxed{45\%}", "45")):
            s = ex.score("numeric", f"We get {box} after 7 days", gold)
            self.assertEqual(s["normalized"]["outcome"], ex.CORRECT, box)

    def test_yes_no(self):
        self.assertEqual(ex.extract_yesno_normalized(r"Yes or no? \boxed{\text{No}}").value, "no")


def _rec(raw, gold, shared=78.0):
    return {"dataset": "arc_easy", "item_id": raw[:12], "raw_output": raw, "gold": gold, "status": "ok",
            "scores": {"strict": ex.extract_choice_strict(raw, LABELS).as_dict() | {"outcome": ex.FORMAT_FAILURE},
                       "normalized": {"mode": "normalized", "value": None, "status": "ambiguous", "span": "A, B",
                                      "outcome": ex.AMBIGUOUS}, "gold": gold},
            "generated_tokens": 5, "prompt_tokens": 5, "thinking_tokens": 0, "empty_answer": False,
            "hit_budget": False, "thinking_truncated": False, "latency_s": 1.0, "peak_vram_mib": 900.0,
            "energy_j": None, "energy_method": None, "win_proc_shared_max_mib": shared}


def _make_run(root, name, model="m", mode="default", recs=None):
    d = root / name
    d.mkdir(parents=True)
    (d / "run.json").write_text(json.dumps({"model": model, "mode": mode}), encoding="utf-8")
    recs = recs or [_rec(r"Option A, no. \boxed{B}", "B"), _rec("Option A or option B", "B")]
    (d / "arc_easy.jsonl").write_text("\n".join(json.dumps(r) for r in recs) + "\n", encoding="utf-8")
    return d


@unittest.skipUnless(importlib.util.find_spec("numpy"), "needs numpy")
class TestRescore(unittest.TestCase):
    def test_corrects_boxed_only_and_leaves_source_untouched(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = _make_run(Path(tmp) / "pilot", "r1")
            before = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in run.iterdir()}
            res = pilot.rescore_run(run, Path(tmp) / "rescored")
            after = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in run.iterdir()}
            self.assertEqual(before, after)
            d = res["datasets"]["arc_easy"]
            self.assertEqual((d["normalized"]["correct"], d["normalized"]["ambiguous"]), (1, 1))
            self.assertEqual(d["strict"]["correct"], 0)
            self.assertEqual(res["rescoring"]["n_outcomes_changed"], 1)
            self.assertEqual(res["rescoring"]["source_sha256"]["arc_easy.jsonl"], before["arc_easy.jsonl"])
            self.assertTrue((Path(tmp) / "rescored" / "r1" / "changes.json").exists())

    def test_spill_limit_ignores_fixed_overhead(self):
        recs = [_rec("x", "B", s) for s in (None, 78.0, 128.0, 900.0)]
        self.assertEqual(pilot._dataset_summary(recs)["spill_items"], 1)


@unittest.skipUnless(importlib.util.find_spec("matplotlib") and importlib.util.find_spec("numpy"), "needs matplotlib")
class TestPilotFigure(unittest.TestCase):
    def test_seven_series_over_five_models_are_drawn_and_rescored_wins(self):
        from llmlab.reporting import checkpoint_figures as cf

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            runs = [("a-1", "default"), ("a-2", "default"), ("b-1", "default"), ("c-1", "non_thinking"),
                    ("c-1", "thinking"), ("c-2", "non_thinking"), ("c-2", "thinking")]
            for i, (model, mode) in enumerate(runs):
                pilot.summarize_run(_make_run(root / "evals" / "pilot", f"r{i}", model, mode))
            pilot.rescore_run(root / "evals" / "pilot" / "r0", root / "evals" / "pilot_rescored")
            with mock.patch.object(cf, "RESULTS_DIR", root):
                acc = {(p["model"], p["mode"]): p["accuracy"] for p in cf._pilot_points()}
                self.assertEqual(acc[("a-1", "default")], 0.5)
                self.assertEqual(acc[("a-2", "default")], 0.0)
                out = root / "fig"
                out.mkdir()
                self.assertEqual(cf.fig_accuracy(out, "vram", "f", "x")["status"], "ok")
                self.assertTrue((out / "f.png").exists())


if __name__ == "__main__":
    unittest.main()
