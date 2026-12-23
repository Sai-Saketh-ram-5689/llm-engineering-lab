"""Detached overnight continuation for the LLM Engineering Lab (2026-12-23 -> 2026-12-24).

It waits for the already-running post-2E pipeline to finish (it never starts a second one), then runs the
remaining approved stages one at a time, each verified by its own output files.

Guarantees
----------
* One instance only: named exclusive lock ``overnight`` (``results/.benchlock/overnight.lock``).
* One GPU workload at a time: the driver holds the ``benchmark`` lock while a GPU stage runs; child processes that take
  the lock themselves inherit it (token + ancestor check).
* Environment guards before every GPU stage: AC power, GPU temperature and free disk, via the existing
  ``run_confirmatory_sequence.gate`` (which also keeps the cooling/idle gap between GPU stages).
* Deadline: no stage is *started* if its estimate would run past ``--deadline`` (default 2026-12-24T01:30Z = 07:00 IST).
* Append-only log ``results/runs/overnight_log.jsonl``; every stage's full output in ``logs/overnight_stages/``.
* Nothing is deleted: failures are recorded and the driver moves on to independent stages (no retry loops).

Usage:  uv run python scripts/overnight_driver.py [--deadline 2026-12-24T01:30Z] [--only a,b]
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))
RESULTS = ROOT / "results"
LOG = RESULTS / "runs" / "overnight_log.jsonl"
STAGE_LOGS = ROOT / "logs" / "overnight_stages"
PILOT_DIR = RESULTS / "evals" / "pilot"
D2F_RUN = RESULTS / "confirmatory" / "phase2d_backends" / "20261221T191750Z"
PIPELINE_LAUNCH = "20261223T175245Z"
EVAL_PACKAGES = ("pyarrow", "langdetect", "nltk", "absl-py", "immutabledict")
IMPORTS = ("pyarrow", "langdetect", "nltk", "absl", "immutabledict")

# model key, quantization, thinking (None = not applicable), estimated minutes
PILOTS = [
    ("qwen2.5-0.5b-instruct", "none", None, 30),
    ("smollm2-360m-instruct", "none", None, 25),
    ("qwen3-0.6b", "none", "off", 35),
    ("qwen2.5-1.5b-instruct", "nf4", None, 45),
    ("qwen3-1.7b", "nf4", "off", 50),
    ("qwen3-0.6b", "none", "on", 60),
    ("qwen3-1.7b", "nf4", "on", 75),
]


@dataclass
class Stage:
    name: str
    build: Callable[[], list[str]]
    verify: Callable[[], tuple[bool, str]]
    est_min: float
    gpu: bool = False
    env: dict[str, str] = field(default_factory=dict)
    commit: tuple[str, ...] = ()
    commit_msg: str = ""


def now() -> float:
    return time.time()


def stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


class Driver:
    def __init__(self, launch: str, deadline: float):
        self.launch, self.deadline = launch, deadline
        self.state: dict[str, str] = {}
        self.last_gpu_end: float | None = None

    def log(self, event: str, **kw) -> None:
        LOG.parent.mkdir(parents=True, exist_ok=True)
        with LOG.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps({"t": stamp(), "launch": self.launch, "event": event, **kw}, default=str) + "\n")

    def git_commit(self, paths: tuple[str, ...], message: str) -> None:
        """Local commit with explicit paths. Never pushes; no AI attribution trailers."""
        try:
            existing = [p for p in paths if (ROOT / p).exists()]
            if not existing:
                return
            subprocess.run(["git", "add", "--", *existing], cwd=ROOT, capture_output=True, text=True, timeout=300)
            porcelain = subprocess.run(["git", "diff", "--cached", "--name-only"], cwd=ROOT, capture_output=True, text=True, timeout=300)
            if not porcelain.stdout.strip():
                return
            r = subprocess.run(["git", "commit", "-m", message], cwd=ROOT, capture_output=True, text=True, timeout=300)
            head = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True, timeout=60)
            self.log("git_commit", message=message, commit=head.stdout.strip(), returncode=r.returncode,
                     files=porcelain.stdout.strip().splitlines()[:20])
        except Exception as error:  # noqa: BLE001
            self.log("git_commit_failed", message=message, error=f"{type(error).__name__}: {error}"[:200])

    def wait_for_pipeline(self, limit_s: float = 5 * 3600) -> dict:
        """Wait, without polling the GPU or the filesystem hard, until no pipeline holds its lock."""
        from llmlab.benchlock import BenchmarkLockError, acquire

        t0 = now()
        while now() - t0 < limit_s and now() < self.deadline:
            try:
                acquire("overnight-probe", allow_inherited=False, name="pipeline").release()
                break
            except BenchmarkLockError:
                time.sleep(60)
        else:
            self.log("pipeline_wait_timeout", waited_min=round((now() - t0) / 60, 1))
            return {"finished": False, "reason": "pipeline still running at the wait limit or deadline"}
        events = [json.loads(x) for x in (RESULTS / "runs" / "pipeline_log.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
        mine = [e for e in events if e.get("launch") == PIPELINE_LAUNCH]
        last = mine[-1] if mine else {}
        outcome = {"finished": True, "last_event": last.get("event"), "status": last.get("status"),
                   "stage": last.get("stage"), "unresolved": last.get("unresolved"),
                   "waited_min": round((now() - t0) / 60, 1)}
        if last.get("event") not in ("pipeline_end",):
            outcome["interrupted"] = True
            outcome["reason"] = (f"pipeline launch {PIPELINE_LAUNCH} ended without a pipeline_end event; "
                                 f"last event was {last.get('event')} on stage {last.get('stage')}")
        self.log("pipeline_finished", **outcome)
        return outcome

    def run(self, stages: list[Stage]) -> dict:
        import run_confirmatory_sequence as seq
        from llmlab.benchlock import BenchmarkLockError, acquire

        self.log("overnight_start", deadline=datetime.fromtimestamp(self.deadline, timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                 stages=[s.name for s in stages])
        for st in stages:
            try:
                ok, why = st.verify()
            except Exception as error:  # noqa: BLE001
                ok, why = False, f"verify raised {type(error).__name__}: {error}"[:200]
            if ok:
                self.state[st.name] = "verified"
                self.log("stage_skip_verified", stage=st.name, evidence=why[:300])
                continue
            if now() + st.est_min * 60 > self.deadline:
                self.state[st.name] = "skipped_deadline"
                self.log("stage_skipped_deadline", stage=st.name, est_min=st.est_min,
                         minutes_left=round((self.deadline - now()) / 60, 1))
                continue
            lock = None
            if st.gpu:
                if not seq.gate(st.name, 60, 300, self.last_gpu_end, 20):
                    self.state[st.name] = "gate_failed"
                    self.log("stage_gate_failed", stage=st.name, note="AC power, GPU temperature or disk guard; see sequence_log.jsonl")
                    continue
                try:
                    lock = acquire(f"overnight:{st.name}")
                except BenchmarkLockError as error:
                    self.state[st.name] = "lock_busy"
                    self.log("stage_lock_busy", stage=st.name, error=str(error)[:200])
                    continue
            try:
                cmd = st.build()
                self.log("stage_start", stage=st.name, cmd=" ".join(cmd)[:400], est_min=st.est_min)
                t0 = now()
                proc = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, env={**os.environ, **st.env})
                out = (proc.stdout or "") + (proc.stderr or "")
                STAGE_LOGS.mkdir(parents=True, exist_ok=True)
                (STAGE_LOGS / f"{self.launch}_{st.name}.log").write_text(out, encoding="utf-8")
                minutes = round((now() - t0) / 60, 1)
                try:
                    ok, why = st.verify()
                except Exception as error:  # noqa: BLE001
                    ok, why = False, f"verify raised {type(error).__name__}: {error}"[:200]
                if ok and proc.returncode == 0:
                    self.state[st.name] = "done"
                    self.log("stage_done", stage=st.name, minutes=minutes, evidence=why[:300])
                elif ok:
                    self.state[st.name] = "done_nonzero_exit"
                    self.log("stage_exit_nonzero_with_valid_outputs", stage=st.name, exit_code=proc.returncode,
                             hex=hex(proc.returncode & 0xFFFFFFFF), minutes=minutes, evidence=why[:300])
                else:
                    self.state[st.name] = "failed"
                    self.log("stage_failed", stage=st.name, exit_code=proc.returncode, minutes=minutes,
                             reason=(why or "no output produced")[:300], tail=out.strip().splitlines()[-4:])
            finally:
                if lock is not None:
                    lock.release()
                    self.last_gpu_end = now()
            if self.state.get(st.name, "").startswith("done") and st.commit:
                self.git_commit(st.commit, st.commit_msg or f"data: {st.name}")
        summary = {"verified": [k for k, v in self.state.items() if v in ("verified", "done", "done_nonzero_exit")],
                   "failed": [k for k, v in self.state.items() if v == "failed"],
                   "skipped": [k for k, v in self.state.items() if v in ("skipped_deadline", "gate_failed", "lock_busy")]}
        self.log("overnight_end", **summary)
        return summary


def build_stages(driver: Driver) -> list[Stage]:
    def jload(p: Path):
        return json.loads(p.read_text(encoding="utf-8"))

    def json_ok(path: Path, check=lambda d: True) -> tuple[bool, str]:
        try:
            return (True, str(path)) if check(jload(path)) else (False, f"{path}: content check failed")
        except (OSError, ValueError, KeyError, TypeError) as error:
            return False, f"{path}: {type(error).__name__}"

    def tests_ok(tag: str):
        def check() -> tuple[bool, str]:
            p = RESULTS / "tests" / f"{tag}.json"
            return json_ok(p, lambda d: d.get("ok") is True)
        return check

    def py(*a: str) -> list[str]:
        return ["uv", "run", "python", *a]

    def pilot_dirs(model: str, thinking: str | None, pool: str = "pilot"):
        found = []
        for d in sorted(PILOT_DIR.glob("*")) if PILOT_DIR.exists() else []:
            meta_path = d / "run.json"
            if not (d / "summary.json").exists() or not meta_path.exists():
                continue
            try:
                meta = jload(meta_path)
            except (OSError, ValueError):
                continue
            text = json.dumps(meta)
            m = meta.get("model") or meta.get("model_key") or ""
            if isinstance(m, dict):
                m = m.get("key", "")
            if m != model and model not in d.name:
                continue
            if meta.get("pool", pool) != pool:
                continue
            if thinking is not None:
                want = thinking == "on"
                got = meta.get("thinking")
                if got is None:
                    got = ("think-on" in d.name) or ('"thinking": true' in text)
                if bool(got) != want:
                    continue
            found.append(d)
        return found

    def numerics_ok() -> tuple[bool, str]:
        return json_ok(D2F_RUN / "numerics" / "numerics_summary.json")

    def clean_2h_session() -> Path | None:
        """The newest session that was run with no agent active and satisfies the full registered design."""
        base = RESULTS / "diagnostics" / "phase2h_host_scheduling"
        for d in sorted(base.glob("*"), reverse=True) if base.exists() else []:
            src, comp = d / "calibration_source.json", d / "completeness.json"
            if not (src.exists() and comp.exists()):
                continue
            try:
                if jload(src).get("clean_session") is True and jload(comp).get("complete") is True:
                    return d
            except (OSError, ValueError, AttributeError):
                continue
        return None

    def clean_2h_ok() -> tuple[bool, str]:
        d = clean_2h_session()
        return (True, str(d)) if d else (False, "no clean, complete 2H monitoring session")

    def clean_2h_analysed() -> tuple[bool, str]:
        d = clean_2h_session()
        if d is None:
            return False, "no clean, complete 2H session to analyse"
        return ((d / "analysis.json").exists(), str(d / "analysis.json"))

    stages: list[Stage] = [
        Stage("verify_phase2", lambda: py("scripts/verify_phase2_artifacts.py"),
              lambda: json_ok(RESULTS / "verification" / "phase2_artifacts.json", lambda d: "phases" in d), est_min=3,
              commit=("results/verification", "results/runs/pipeline_log.jsonl", "results/runs/sequence_log.jsonl",
                      "results/diagnostics/phase2h_host_scheduling", "results/model_smoke"),
              commit_msg="data(2H,2B-2E): phase 2 artifact verification, 2H monitoring session and model smoke tests"),
        Stage("tests_cpu", lambda: py("scripts/run_tests.py", "--tag", "cpu"), tests_ok("cpu"), est_min=5),
        Stage("tests_gpu", lambda: py("scripts/run_tests.py", "--tag", "gpu"), tests_ok("gpu"), est_min=8, gpu=True,
              env={"LLMLAB_RUN_GPU_TESTS": "1"}),
        Stage("mon_2H_clean", lambda: py("scripts/run_clean_2h_monitor.py"), clean_2h_ok, est_min=75, gpu=True),
        Stage("an_2H_clean", lambda: py("-m", "llmlab.diagnostics.host_scheduling", "analyse", str(clean_2h_session())),
              clean_2h_analysed, est_min=5,
              commit=("results/diagnostics/phase2h_host_scheduling", "docs/integrity", "docs/protocols"),
              commit_msg="data(2H): clean monitoring session and registered analysis; earlier session annotated as exploratory"),
        Stage("deps_evals", lambda: py("scripts/install_eval_deps.py"),
              lambda: json_ok(RESULTS / "environment" / "eval_dependencies.json", lambda d: d.get("all_importable") is True),
              est_min=10, commit=("results/environment", "docs/overnight_checkpoint.md"),
              commit_msg="chore(evals): record optional evaluation dependency versions (lockfile unchanged)"),
        Stage("tests_after_deps", lambda: py("scripts/run_tests.py", "--tag", "after_deps"), tests_ok("after_deps"), est_min=5,
              commit=("results/tests",), commit_msg="test: full suite before and after the evaluation dependency install"),
        Stage("fetch_datasets", lambda: py("scripts/fetch_datasets.py"),
              lambda: json_ok(RESULTS / "evals" / "dataset_fetch.json", lambda d: d.get("all_ok") is True), est_min=20),
        Stage("freeze_pools", lambda: py("scripts/freeze_pools.py"),
              lambda: json_ok(RESULTS / "evals" / "samples" / "pool_verification.json", lambda d: d.get("all_ok") is True),
              est_min=5, commit=("results/evals/dataset_fetch.json", "results/evals/samples"),
              commit_msg="data(phase3): fetch pinned datasets; freeze and verify dev/pilot/confirmatory pools"),
        Stage("ifeval_reference", lambda: py("-m", "llmlab.evals.ifeval_validate", "--synthetic", "--out",
                                             str(RESULTS / "evals" / "ifeval_validation")),
              lambda: json_ok(RESULTS / "evals" / "ifeval_validation" / "agreement_synthetic.json",
                              lambda d: "instruction_level_agreement" in d), est_min=8,
              commit=("results/evals/ifeval_validation",),
              commit_msg="data(phase3): IFEval agreement against the vendored official reference (synthetic edge cases)"),
        Stage("numerics_2df", lambda: py("-m", "llmlab.confirmatory.attention_numerics", "collect", str(D2F_RUN)),
              numerics_ok, est_min=70, gpu=True),
        Stage("numerics_2df_analyse", lambda: py("-m", "llmlab.confirmatory.attention_numerics", "analyse", str(D2F_RUN)),
              numerics_ok, est_min=5,
              commit=("results/confirmatory/phase2d_backends", "results/evals/samples"),
              commit_msg="data(2D-F): registered numerical agreement and downstream accuracy"),
    ]
    for model, quant, thinking, est in PILOTS:
        name = f"pilot_{model}_{quant}" + (f"_think-{thinking}" if thinking else "")
        cmd = ["-m", "llmlab.evals.pilot", "run", "--model", model, "--datasets", "gsm8k,arc_easy,boolq,ifeval",
               "--n", "50", "--pool", "pilot", "--quantization", quant]
        if thinking:
            cmd += ["--thinking", thinking]
        stages.append(Stage(name, lambda c=cmd: py(*c),
                            lambda m=model, t=thinking: ((len(pilot_dirs(m, t)) > 0), f"pilot run dir for {m} thinking={t}"),
                            est_min=est, gpu=True, commit=("results/evals/pilot",),
                            commit_msg=f"data(phase3): exploratory pilot evaluation, {model} {quant}" + (f" thinking={thinking}" if thinking else "")))
    stages.append(Stage("reports", lambda: py("-m", "llmlab.reporting.checkpoint_figures", "--out",
                                              str(RESULTS / "reports" / "overnight_20261224" / "figures")),
                        lambda: ((RESULTS / "reports" / "overnight_20261224" / "figures").exists()
                                 and any((RESULTS / "reports" / "overnight_20261224" / "figures").glob("*.png")),
                                 "figures"), est_min=10,
                        commit=("results/reports",), commit_msg="report: consolidated figures from measured evidence"))
    return stages


def main() -> int:
    from llmlab.benchlock import BenchmarkLockError, acquire

    ap = argparse.ArgumentParser()
    ap.add_argument("--deadline", default="2026-12-24T01:30Z")
    ap.add_argument("--only", default="")
    args = ap.parse_args()
    deadline = datetime.strptime(args.deadline, "%Y-%m-%dT%H:%MZ").replace(tzinfo=timezone.utc).timestamp()
    launch = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    driver = Driver(launch, deadline)
    try:
        lock = acquire("overnight", name="overnight")
    except BenchmarkLockError as error:
        driver.log("overnight_launch_blocked", reason=str(error)[:300])
        print(f"ERROR: {error}", file=sys.stderr)
        return 7
    try:
        driver.log("waiting_for_pipeline", pipeline_launch=PIPELINE_LAUNCH)
        outcome = driver.wait_for_pipeline()
        if not outcome["finished"]:
            driver.log("overnight_end", verified=[], failed=[], skipped=["all: pipeline did not finish in time"])
            return 3
        stages = build_stages(driver)
        if args.only:
            wanted = set(args.only.split(","))
            stages = [s for s in stages if s.name in wanted]
        summary = driver.run(stages)
        subprocess.run(["uv", "run", "python", "scripts/write_overnight_checkpoint.py"], cwd=ROOT, capture_output=True, text=True)
        driver.git_commit(("docs/overnight_checkpoint.md", "results/runs/overnight_log.jsonl", "SESSION_HANDOFF.md",
                           "RESEARCH_PROGRESS.md"), "docs: overnight checkpoint (2026-12-24)")
        print(json.dumps(summary, indent=1))
        return 0 if not summary["failed"] else 9
    finally:
        lock.release()


if __name__ == "__main__":
    sys.exit(main())
