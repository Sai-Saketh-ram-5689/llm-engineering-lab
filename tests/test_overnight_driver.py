"""Dependency-aware execution and evidence-based verification in the overnight driver.

Each test pins one way the 2026-12-23 overnight run recorded success it had not earned.
"""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import overnight_driver as od  # noqa: E402
from llmlab import overnight_verify as ov  # noqa: E402


def _stage(name: str, ok: bool, *, requires: tuple[str, ...] = (), exit_code: int = 0,
           allow_nonzero_exit: bool = False, pre_verified: bool = False) -> od.Stage:
    """A stage whose command exits with ``exit_code`` and whose verifier returns ``ok`` once it has run.

    The driver verifies before running too (that is how it resumes), so unless ``pre_verified`` is set the
    first verification reports "not produced yet".
    """
    calls = {"n": 0}

    def verify() -> tuple[bool, str]:
        calls["n"] += 1
        if not pre_verified and calls["n"] == 1:
            return False, f"{name}: not produced yet"
        return ok, f"{name}: synthetic verdict {ok}"

    return od.Stage(
        name=name,
        build=lambda: [sys.executable, "-c", f"raise SystemExit({exit_code})"],
        verify=verify,
        est_min=0.01,
        requires=requires,
        allow_nonzero_exit=allow_nonzero_exit,
    )


class DriverDependencyTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self._log = od.LOG
        od.LOG = Path(self._tmp.name) / "overnight_log.jsonl"
        self._stage_logs = od.STAGE_LOGS
        od.STAGE_LOGS = Path(self._tmp.name) / "stages"
        self.driver = od.Driver("testlaunch", od.now() + 3600)

    def tearDown(self) -> None:
        od.LOG, od.STAGE_LOGS = self._log, self._stage_logs
        self._tmp.cleanup()

    def events(self) -> list[dict]:
        return [json.loads(x) for x in od.LOG.read_text(encoding="utf-8").splitlines() if x.strip()]

    def test_a_failed_prerequisite_blocks_the_dependent_stage(self):
        summary = self.driver.run([_stage("collect", ok=False), _stage("analyse", ok=True, requires=("collect",))])
        self.assertEqual(summary["failed"], ["collect"])
        self.assertEqual(summary["blocked"], ["analyse"])
        self.assertNotIn("analyse", summary["verified"])
        blocked = [e for e in self.events() if e["event"] == "stage_blocked"]
        self.assertEqual(blocked[0]["blocked_by"], ["collect"])
        # The blocked stage never started.
        self.assertEqual([e["stage"] for e in self.events() if e["event"] == "stage_start"], ["collect"])

    def test_a_stage_never_reached_also_blocks(self):
        summary = self.driver.run([_stage("analyse", ok=True, requires=("collect",))])
        self.assertEqual(summary["blocked"], ["analyse"])
        blocked = [e for e in self.events() if e["event"] == "stage_blocked"][0]
        self.assertEqual(blocked["blocker_states"], {"collect": "not reached"})

    def test_satisfied_prerequisites_let_the_stage_run(self):
        summary = self.driver.run([_stage("collect", ok=True), _stage("analyse", ok=True, requires=("collect",))])
        self.assertEqual(summary["failed"], [])
        self.assertEqual(summary["blocked"], [])
        self.assertEqual(sorted(summary["verified"]), ["analyse", "collect"])

    def test_nonzero_exit_fails_even_when_outputs_look_complete(self):
        summary = self.driver.run([_stage("ifeval", ok=True, exit_code=1)])
        self.assertEqual(summary["failed"], ["ifeval"])
        event = [e for e in self.events() if e["event"] == "stage_failed_nonzero_exit"][0]
        self.assertEqual(event["exit_code"], 1)

    def test_nonzero_exit_is_tolerated_only_where_declared(self):
        summary = self.driver.run([_stage("timing", ok=True, exit_code=3, allow_nonzero_exit=True)])
        self.assertEqual(summary["failed"], [])
        self.assertIn("timing", summary["verified"])
        self.assertTrue(any(e["event"] == "stage_exit_nonzero_with_valid_outputs" for e in self.events()))

    def test_deadline_skips_rather_than_truncating_a_stage(self):
        driver = od.Driver("deadline", od.now() + 30)
        long_stage = _stage("long", ok=True)
        long_stage.est_min = 60
        summary = driver.run([long_stage])
        self.assertEqual(summary["skipped"], ["long"])
        self.assertTrue(any(e["event"] == "stage_skipped_deadline" for e in self.events()))

    def test_a_verified_stage_is_skipped_so_runs_resume(self):
        summary = self.driver.run([_stage("already", ok=True, pre_verified=True)])
        self.assertIn("already", summary["verified"])
        self.assertTrue(any(e["event"] == "stage_skip_verified" for e in self.events()))
        self.assertEqual([e for e in self.events() if e["event"] == "stage_start"], [])


class DeadlineTest(unittest.TestCase):
    def test_absolute_and_relative_forms(self):
        self.assertAlmostEqual(od.parse_deadline("+10") - od.now(), 600, delta=5)
        self.assertEqual(od.parse_deadline("2026-12-25T01:30Z"), od.parse_deadline("2026-12-25T01:30:00Z"))

    def test_unparsable_deadline_is_refused(self):
        with self.assertRaises(SystemExit):
            od.parse_deadline("tomorrow morning")

    def test_minimum_runtime_is_declared(self):
        self.assertGreater(od.MIN_RUNTIME_MIN, 0)


class NumericsVerifierTest(unittest.TestCase):
    """A summary file is not proof of collection."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.run_dir = Path(self._tmp.name)
        (self.run_dir / "numerics").mkdir()

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def write_summary(self, payload: dict) -> None:
        (self.run_dir / "numerics" / "numerics_summary.json").write_text(json.dumps(payload), encoding="utf-8")

    def test_empty_collection_is_not_verified(self):
        ok, why = ov.numerics_collection_ok(self.run_dir)
        self.assertFalse(ok)
        self.assertIn("collection stages not complete", why)

    def test_the_overnight_summary_does_not_pass_the_analysis_verifier(self):
        # Exactly what the 2026-12-23 run produced and committed.
        self.write_summary({"stages_complete": False, "H-D5": {"status": "numerics incomplete"},
                            "greedy": {"sdpa_default L=512": {"n_prompts": 0}}})
        ok, why = ov.numerics_analysis_ok(self.run_dir)
        self.assertFalse(ok)
        self.assertIn("stages_complete is False", why)

    def test_analysis_without_paired_observations_is_not_verified(self):
        self.write_summary({"stages_complete": True,
                            "H-D5": {"tasks": {"arc_easy_val": {"n_paired": 0}, "boolq_long": {"n_paired": 0}}},
                            "greedy": {"sdpa_default L=512": {"n_prompts": 16}}})
        ok, why = ov.numerics_analysis_ok(self.run_dir)
        self.assertFalse(ok)
        self.assertIn("no paired observations", why)

    def test_complete_analysis_is_verified(self):
        self.write_summary({"stages_complete": True,
                            "H-D5": {"tasks": {"arc_easy_val": {"n_paired": 300, "decision": "equivalent"},
                                               "boolq_long": {"n_paired": 300, "decision": "equivalent"}}},
                            "greedy": {"sdpa_default L=512": {"n_prompts": 16}}})
        ok, why = ov.numerics_analysis_ok(self.run_dir)
        self.assertTrue(ok, why)

    def test_invalid_json_is_never_a_success(self):
        (self.run_dir / "numerics" / "numerics_summary.json").write_text("{truncated", encoding="utf-8")
        ok, why = ov.numerics_analysis_ok(self.run_dir)
        self.assertFalse(ok)
        self.assertIn("JSONDecodeError", why)

    def test_collection_matrix_gaps_are_reported(self):
        out = self.run_dir / "numerics"
        for stage in ov.NUMERICS_STAGES:
            (out / f"stage_{stage}.done").write_text("{}", encoding="utf-8")
        (out / "teacher_forced.jsonl").write_text(
            "\n".join(json.dumps({"arm": a, "L": length}) for a in ov.TF_ARMS_SDPA for length in ov.TF_LENGTHS),
            encoding="utf-8")
        (out / "greedy.jsonl").write_text(json.dumps({"arm": "eager", "L": 512}), encoding="utf-8")
        (out / "downstream.jsonl").write_text(json.dumps({"task": "arc_easy_val", "arm": "eager"}), encoding="utf-8")
        ok, why = ov.numerics_collection_ok(self.run_dir)
        self.assertFalse(ok)
        self.assertIn("gaps in the registered matrix", why)

    def test_a_torn_record_line_is_not_counted(self):
        path = self.run_dir / "numerics" / "greedy.jsonl"
        path.write_text(json.dumps({"arm": "eager", "L": 512}) + "\n{\"arm\": \"eag", encoding="utf-8")
        self.assertEqual(len(ov.jsonl(path)), 1)


class PilotVerifierTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.pilot_dir = Path(self._tmp.name)
        self.datasets = ("gsm8k", "arc_easy")

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def make_run(self, name: str, model: str, mode: str, pool: str = "pilot", n: int = 5,
                 status: str = "ok", summary: bool = True) -> Path:
        run_dir = self.pilot_dir / name
        run_dir.mkdir()
        (run_dir / "run.json").write_text(json.dumps({"model": model, "mode": mode, "pool": pool}), encoding="utf-8")
        if summary:
            (run_dir / "summary.json").write_text("{}", encoding="utf-8")
        for key in self.datasets:
            (run_dir / f"{key}.jsonl").write_text(
                "\n".join(json.dumps({"item_id": f"{key}-{i}", "status": status, "sample_pool": pool})
                          for i in range(n)), encoding="utf-8")
        return run_dir

    def test_an_empty_run_directory_is_not_a_completed_pilot(self):
        (self.pilot_dir / "20261223T203354Z_pilot_qwen3-0.6b_non_thinking_fp16").mkdir()
        ok, why = ov.pilot_ok(self.pilot_dir, "qwen3-0.6b", "off", self.datasets, 5)
        self.assertFalse(ok)
        self.assertIn("no pilot run directory", why)

    def test_missing_records_are_reported(self):
        self.make_run("r1", "qwen3-0.6b", "non_thinking", n=3)
        ok, why = ov.pilot_ok(self.pilot_dir, "qwen3-0.6b", "off", self.datasets, 5)
        self.assertFalse(ok)
        self.assertIn("3 of 5 records", why)

    def test_all_errored_records_are_not_a_completed_pilot(self):
        self.make_run("r1", "qwen3-0.6b", "non_thinking", n=5, status="error")
        ok, why = ov.pilot_ok(self.pilot_dir, "qwen3-0.6b", "off", self.datasets, 5)
        self.assertFalse(ok)
        self.assertIn("0 of 5 records with status ok", why)

    def test_missing_summary_is_reported(self):
        self.make_run("r1", "qwen3-0.6b", "non_thinking", n=5, summary=False)
        ok, why = ov.pilot_ok(self.pilot_dir, "qwen3-0.6b", "off", self.datasets, 5)
        self.assertFalse(ok)
        self.assertIn("no summary.json", why)

    def test_thinking_mode_is_read_from_run_json_not_the_directory_name(self):
        # The old verifier looked for 'think-on' in the directory name, which pilot.run never writes.
        self.make_run("20261223T205957Z_pilot_qwen3-0.6b_thinking_fp16", "qwen3-0.6b", "thinking", n=5)
        ok, why = ov.pilot_ok(self.pilot_dir, "qwen3-0.6b", "on", self.datasets, 5)
        self.assertTrue(ok, why)
        ok_off, _ = ov.pilot_ok(self.pilot_dir, "qwen3-0.6b", "off", self.datasets, 5)
        self.assertFalse(ok_off)

    def test_a_dev_pool_run_does_not_satisfy_a_pilot_stage(self):
        self.make_run("r1", "qwen3-0.6b", "non_thinking", pool="dev", n=5)
        ok, _ = ov.pilot_ok(self.pilot_dir, "qwen3-0.6b", "off", self.datasets, 5)
        self.assertFalse(ok)

    def test_a_complete_run_is_verified(self):
        run_dir = self.make_run("r1", "qwen3-0.6b", "non_thinking", n=5)
        ok, why = ov.pilot_ok(self.pilot_dir, "qwen3-0.6b", "off", self.datasets, 5)
        self.assertTrue(ok, why)
        self.assertEqual(why, str(run_dir))


class AcceptanceVerifierTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_failed_reference_agreement_is_not_acceptance(self):
        path = self.dir / "agreement_synthetic.json"
        path.write_text(json.dumps({"passed": False, "n_disagreements": 4,
                                    "instruction_level_agreement": {"strict": 0.9852941176470589,
                                                                    "loose": 0.9852941176470589}}),
                        encoding="utf-8")
        ok, why = ov.ifeval_agreement_ok(path)
        self.assertFalse(ok)
        self.assertIn("passed=False", why)
        self.assertIn("4 disagreements", why)

    def test_passing_agreement_is_acceptance(self):
        path = self.dir / "agreement_synthetic.json"
        path.write_text(json.dumps({"passed": True, "n_disagreements": 0,
                                    "instruction_level_agreement": {"strict": 1.0, "loose": 1.0}}), encoding="utf-8")
        self.assertTrue(ov.ifeval_agreement_ok(path)[0])

    def test_pool_verification_must_report_all_ok(self):
        path = self.dir / "pool_verification.json"
        path.write_text(json.dumps({"all_ok": False, "problems": ["gsm8k: PoolError"]}), encoding="utf-8")
        self.assertFalse(ov.pools_ok(path)[0])
        path.write_text(json.dumps({"all_ok": True, "problems": []}), encoding="utf-8")
        self.assertTrue(ov.pools_ok(path)[0])

    def test_tests_must_report_ok(self):
        (self.dir / "tests").mkdir()
        (self.dir / "tests" / "cpu.json").write_text(json.dumps({"ok": False, "failures": 2}), encoding="utf-8")
        self.assertFalse(ov.tests_ok(self.dir, "cpu")[0])
        (self.dir / "tests" / "cpu.json").write_text(json.dumps({"ok": True}), encoding="utf-8")
        self.assertTrue(ov.tests_ok(self.dir, "cpu")[0])

    def test_figures_must_exist(self):
        self.assertFalse(ov.figures_ok(self.dir / "figures")[0])
        (self.dir / "figures").mkdir()
        self.assertFalse(ov.figures_ok(self.dir / "figures")[0])
        (self.dir / "figures" / "f1.png").write_bytes(b"x")
        self.assertTrue(ov.figures_ok(self.dir / "figures")[0])


if __name__ == "__main__":
    unittest.main()


class RamGuardTest(unittest.TestCase):
    """run_confirmatory_sequence.gate guards AC, temperature and disk but not host memory."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self._log = od.LOG
        od.LOG = Path(self._tmp.name) / "overnight_log.jsonl"
        self.driver = od.Driver("ramtest", od.now() + 3600)

    def tearDown(self) -> None:
        od.LOG = self._log
        self._tmp.cleanup()

    def events(self) -> list[dict]:
        return [json.loads(x) for x in od.LOG.read_text(encoding="utf-8").splitlines() if x.strip()]

    def test_enough_free_ram_passes_without_waiting(self):
        self.assertTrue(self.driver.wait_for_ram("stage", need_gib=0.0))
        self.assertFalse(od.LOG.exists() and self.events())

    def test_insufficient_ram_is_refused_after_a_bounded_wait(self):
        # need_gib far above any real machine, wait budget ~0: must give up, not loop.
        started = od.now()
        self.assertFalse(self.driver.wait_for_ram("numerics_2df", need_gib=10_000.0, wait_min=0.01))
        self.assertLess(od.now() - started, 90)
        events = {e["event"] for e in self.events()}
        self.assertIn("ram_wait", events)
        self.assertIn("stop_low_ram", events)

    def test_the_wait_never_runs_past_the_deadline(self):
        driver = od.Driver("ramdeadline", od.now() + 1)
        self.assertFalse(driver.wait_for_ram("stage", need_gib=10_000.0, wait_min=600))

    def test_threshold_is_declared(self):
        self.assertGreaterEqual(od.MIN_FREE_RAM_GIB, 3.0)
