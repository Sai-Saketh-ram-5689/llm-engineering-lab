"""Detached overnight continuation for the LLM Engineering Lab.

It optionally waits for a named pipeline launch to finish (it never starts a second one), then runs the
remaining approved stages one at a time, each verified against its own output files.

Guarantees
----------
* **Dependency-aware**: each stage declares ``requires``; a stage whose prerequisite is not verified is
  recorded as ``blocked`` and never runs. (On 2026-12-23 the analysis stage ran after its collection
  stage had failed and produced an empty summary, and seven pilots ran after pool verification failed.)
* **Evidence, not existence**: every verifier is in ``llmlab.overnight_verify`` and checks the registered
  observations -- raw record files and matrix coverage for the numerics, per-dataset valid record counts
  for a pilot, ``passed`` for the IFEval reference comparison, ``all_ok`` for pool verification. Invalid
  JSON is never a success, and a non-zero exit fails the stage unless ``allow_nonzero_exit`` is set for a
  stage whose exit code is known to be unreliable.
* One instance only: named exclusive lock ``overnight`` (``results/.benchlock/overnight.lock``).
* One GPU workload at a time: the driver holds the ``benchmark`` lock while a GPU stage runs; child processes that take
  the lock themselves inherit it (token + ancestor check).
* Environment guards before every GPU stage: AC power, GPU temperature and free disk, via the existing
  ``run_confirmatory_sequence.gate`` (which also keeps the cooling/idle gap between GPU stages).
* Deadline: ``--deadline`` is required and must leave real time; no stage is *started* if its estimate
  would run past it. A deadline already passed is refused rather than reported as a run with everything
  skipped.
* Append-only log ``results/runs/overnight_log.jsonl``; every stage's full output in ``logs/overnight_stages/``.
* Nothing is deleted: failures are recorded and the driver moves on to independent stages (no retry loops).

Usage::

    uv run python scripts/overnight_driver.py --deadline 2026-12-25T01:30Z
    uv run python scripts/overnight_driver.py --deadline +480 --only numerics_2df,numerics_2df_analyse
    uv run python scripts/overnight_driver.py --deadline 2026-12-25T01:30Z --pipeline-launch 20261224T...Z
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
RUNS = RESULTS / "runs"
LOG = RUNS / "overnight_log.jsonl"
STAGE_LOGS = ROOT / "logs" / "overnight_stages"
PILOT_DIR = RESULTS / "evals" / "pilot"
D2F_RUN = RESULTS / "confirmatory" / "phase2d_backends" / "20261221T191750Z"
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
    requires: tuple[str, ...] = ()
    #: Only for a stage whose exit code is known to be unreliable while its outputs are complete
    #: (Phase 2D-F timing collection crashes in torch_cpu.dll *after* writing its terminal record;
    #: see docs/protocols amendment A3). Never set for a stage whose exit code reports its verdict.
    allow_nonzero_exit: bool = False


#: Stage states that satisfy another stage's prerequisite.
SATISFIED = ("verified", "done", "done_nonzero_exit")


#: A run with less than this much time left would skip every stage; refuse rather than report a pass.
MIN_RUNTIME_MIN = 10.0
#: Host RAM a GPU stage needs free before it loads a model. run_confirmatory_sequence.gate guards AC power,
#: GPU temperature and disk but not memory; loading an NF4 1.7B checkpoint with ~1 GiB free thrashes the
#: page file and distorts every timing in the run. Waited for, bounded, never bypassed.
MIN_FREE_RAM_GIB = 3.0
#: One shared budget for the whole launch, not one per stage. Seven stages blocked by the same host
#: condition used to burn 7 x 45 min waiting separately while nothing changed; the budget is spent once,
#: replenished only when a wait actually succeeds (which proves the shortage was transient), and every
#: later stage blocked by the same condition is deferred at once instead of waited on again.
RAM_WAIT_MIN = 45.0
#: Stages set aside because a host resource never freed up. Not a failure of the experiment and not a
#: gate fault: the configuration is still outstanding and a later session runs it unchanged.
DEFERRED = "deferred_resource"
DEADLINE_FORMATS = ("%Y-%m-%dT%H:%M:%SZ", "%Y-%m-%dT%H:%MZ", "%Y-%m-%d %H:%M")


def now() -> float:
    return time.time()


def stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def parse_deadline(text: str) -> float:
    """UTC stop time as an epoch timestamp. Accepts an absolute time or ``+<minutes>``."""
    text = text.strip()
    if text.startswith("+"):
        return now() + float(text[1:]) * 60
    for fmt in DEADLINE_FORMATS:
        try:
            return datetime.strptime(text, fmt).replace(tzinfo=timezone.utc).timestamp()
        except ValueError:
            continue
    raise SystemExit(f"could not parse --deadline {text!r}; use e.g. 2026-12-25T01:30Z or +480")


class Driver:
    def __init__(self, launch: str, deadline: float, pipeline_launch: str | None = None):
        self.launch, self.deadline = launch, deadline
        self.pipeline_launch = pipeline_launch
        self.state: dict[str, str] = {}
        self.last_gpu_end: float | None = None
        #: Seconds of waiting left for the host-RAM condition, shared by every stage in this launch.
        self.ram_budget_s: float = RAM_WAIT_MIN * 60

    def log(self, event: str, **kw) -> None:
        LOG.parent.mkdir(parents=True, exist_ok=True)
        with LOG.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps({"t": stamp(), "launch": self.launch, "event": event, **kw}, default=str) + "\n")

    def git(self, *args: str, timeout: float = 300) -> subprocess.CompletedProcess:
        """Run one git command. The caller checks returncode; nothing here is silent."""
        return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, timeout=timeout)

    def record_uncommitted(self, paths: tuple[str, ...], message: str, reason: str) -> None:
        """Note evidence that is on disk but not in history, so the next session commits it.

        Nothing is reset, checked out, cleaned or deleted: a commit that does not happen must never cost
        a measurement. The note is additive and keyed by message, so repeated launches do not lose an
        earlier entry.
        """
        try:
            note = RUNS / "uncommitted_evidence.json"
            entries = json.loads(note.read_text(encoding="utf-8")) if note.exists() else []
            entries = [e for e in entries if e.get("message") != message]
            entries.append({"t": stamp(), "launch": self.launch, "paths": list(paths),
                            "message": message, "reason": reason[:500]})
            note.parent.mkdir(parents=True, exist_ok=True)
            note.write_text(json.dumps(entries, indent=2), encoding="utf-8")
        except Exception as error:  # noqa: BLE001
            self.log("uncommitted_note_failed", message=message, error=f"{type(error).__name__}: {error}"[:200])

    def git_commit(self, paths: tuple[str, ...], message: str) -> bool:
        """Local commit with explicit paths. Never pushes; no AI attribution trailers.

        Every git invocation's return code is checked and every failure is logged with git's own stderr.
        A commit that does not happen leaves the files exactly where they are and is recorded in
        results/runs/uncommitted_evidence.json; it is never passed off as a success and never silent.
        """
        try:
            existing = [p for p in paths if (ROOT / p).exists()]
            if not existing:
                self.log("git_commit_noop", message=message, reason="none of the declared paths exist",
                         paths=list(paths))
                return False

            add = self.git("add", "--", *existing)
            if add.returncode != 0 and "index.lock" in (add.stderr or ""):
                # Another git process held the index for a moment. One bounded retry, then report.
                self.log("git_add_retry", message=message, error=(add.stderr or "").strip()[:300])
                time.sleep(15)
                add = self.git("add", "--", *existing)
            if add.returncode != 0:
                self.log("git_add_failed", message=message, returncode=add.returncode,
                         error=(add.stderr or add.stdout or "").strip()[:500], paths=existing)
                self.record_uncommitted(paths, message, f"git add exit {add.returncode}: {(add.stderr or '').strip()[:200]}")
                return False

            staged = self.git("diff", "--cached", "--name-only")
            if staged.returncode != 0:
                self.log("git_diff_failed", message=message, returncode=staged.returncode,
                         error=(staged.stderr or "").strip()[:500])
                self.record_uncommitted(paths, message, f"git diff --cached exit {staged.returncode}")
                return False
            files = staged.stdout.strip().splitlines()
            if not files:
                # Genuinely nothing new under those paths. Recorded, because the alternative is a stage
                # that reports done with no commit and no explanation anywhere.
                self.log("git_commit_noop", message=message, reason="nothing staged under the declared paths",
                         paths=existing)
                return False

            commit = self.git("commit", "-m", message)
            if commit.returncode != 0:
                self.log("git_commit_failed", message=message, returncode=commit.returncode,
                         error=(commit.stderr or commit.stdout or "").strip()[:500], files=files[:20])
                self.record_uncommitted(paths, message, f"git commit exit {commit.returncode}: {(commit.stderr or commit.stdout or '').strip()[:200]}")
                return False

            head = self.git("rev-parse", "--short", "HEAD", timeout=60)
            self.log("git_commit", message=message, commit=head.stdout.strip(), returncode=commit.returncode,
                     files=files[:20], file_count=len(files))
            return True
        except Exception as error:  # noqa: BLE001
            self.log("git_commit_failed", message=message, error=f"{type(error).__name__}: {error}"[:200])
            self.record_uncommitted(paths, message, f"{type(error).__name__}: {error}"[:200])
            return False

    def wait_for_ram(self, stage: str, need_gib: float = MIN_FREE_RAM_GIB) -> bool:
        """Wait, bounded by one budget shared across the launch, for enough free host RAM.

        Returns True when the stage may load a model. Returns False when it may not, in which case the
        caller defers the stage. The 3 GiB floor itself is never lowered or bypassed. The host's own
        applications are never signalled, and no memory-compression or page-file setting is touched:
        the only lever here is patience, and it is spent once for the whole launch rather than once per
        stage, because seven stages queued behind one shortage are one shortage, not seven.
        """
        import psutil

        free = lambda: psutil.virtual_memory().available / 2**30  # noqa: E731
        first = free()
        if first >= need_gib:
            return True
        if self.ram_budget_s <= 0:
            self.log("ram_budget_spent", stage=stage, available_gib=round(first, 2), need_gib=need_gib,
                     note="the shared host-RAM wait budget for this launch is already spent; deferring "
                          "without waiting again rather than repeating the same wait per stage")
            return False
        deadline = min(now() + self.ram_budget_s, self.deadline)
        t0 = now()
        self.log("ram_wait", stage=stage, available_gib=round(first, 2), need_gib=need_gib,
                 wait_min=round((deadline - now()) / 60, 1), shared_budget_min=round(self.ram_budget_s / 60, 1))
        try:
            while now() < deadline:
                time.sleep(max(0.0, min(30.0, deadline - now())))
                if free() >= need_gib:
                    self.ram_budget_s = RAM_WAIT_MIN * 60  # the shortage was transient; restore the budget
                    self.log("ram_wait_satisfied", stage=stage, available_gib=round(free(), 2),
                             waited_min=round((now() - t0) / 60, 1))
                    return True
            self.log("stop_low_ram", stage=stage, need_gib=need_gib, available_gib=round(free(), 2),
                     waited_min=round((now() - t0) / 60, 1))
            return False
        finally:
            if not (free() >= need_gib):
                self.ram_budget_s = max(0.0, self.ram_budget_s - (now() - t0))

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
        mine = [e for e in events if e.get("launch") == self.pipeline_launch]
        last = mine[-1] if mine else {}
        outcome = {"finished": True, "last_event": last.get("event"), "status": last.get("status"),
                   "stage": last.get("stage"), "unresolved": last.get("unresolved"),
                   "waited_min": round((now() - t0) / 60, 1)}
        if last.get("event") not in ("pipeline_end",):
            outcome["interrupted"] = True
            outcome["reason"] = (f"pipeline launch {self.pipeline_launch} ended without a pipeline_end event; "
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
            blocked = [r for r in st.requires if self.state.get(r) not in SATISFIED]
            if blocked:
                self.state[st.name] = "blocked"
                self.log("stage_blocked", stage=st.name, blocked_by=blocked,
                         blocker_states={r: self.state.get(r, "not reached") for r in blocked},
                         note="a stage never runs on unverified prerequisites")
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
                if not self.wait_for_ram(st.name):
                    self.state[st.name] = DEFERRED
                    self.log("stage_deferred_resource", stage=st.name, resource="host_ram",
                             need_gib=MIN_FREE_RAM_GIB,
                             note=f"free host RAM stayed below {MIN_FREE_RAM_GIB} GiB; a model load would thrash "
                                  "the page file and distort the timings. The configuration is outstanding, "
                                  "not failed, and a later session runs it unchanged.")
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
                elif ok and st.allow_nonzero_exit:
                    self.state[st.name] = "done_nonzero_exit"
                    self.log("stage_exit_nonzero_with_valid_outputs", stage=st.name, exit_code=proc.returncode,
                             hex=hex(proc.returncode & 0xFFFFFFFF), minutes=minutes, evidence=why[:300])
                elif ok:
                    # Outputs look complete but the stage reported failure: its own verdict wins.
                    self.state[st.name] = "failed"
                    self.log("stage_failed_nonzero_exit", stage=st.name, exit_code=proc.returncode, minutes=minutes,
                             reason=f"exit {proc.returncode} with outputs present: {why}"[:300],
                             tail=out.strip().splitlines()[-4:])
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
        summary = {"verified": [k for k, v in self.state.items() if v in SATISFIED],
                   "failed": [k for k, v in self.state.items() if v == "failed"],
                   "blocked": [k for k, v in self.state.items() if v == "blocked"],
                   "deferred": [k for k, v in self.state.items() if v == DEFERRED],
                   "skipped": [k for k, v in self.state.items() if v in ("skipped_deadline", "gate_failed", "lock_busy")],
                   "states": dict(self.state)}
        self.log("overnight_end", **summary)
        return summary


def build_stages(driver: Driver) -> list[Stage]:
    from llmlab import overnight_verify as verify

    H2_DIR = RESULTS / "diagnostics" / "phase2h_host_scheduling"
    FIGURES = RESULTS / "reports" / "overnight_20261224" / "figures"
    DATASETS = ("gsm8k", "arc_easy", "boolq", "ifeval")
    PILOT_N = 50

    def py(*a: str) -> list[str]:
        return ["uv", "run", "python", *a]

    def json_ok(path: Path, check=lambda d: True) -> tuple[bool, str]:
        return verify.json_ok(path, check)

    def clean_2h_session() -> Path | None:
        return verify.clean_2h_session(H2_DIR)

    stages: list[Stage] = [
        Stage("verify_phase2", lambda: py("scripts/verify_phase2_artifacts.py"),
              lambda: json_ok(RESULTS / "verification" / "phase2_artifacts.json", lambda d: "phases" in d), est_min=3,
              commit=("results/verification", "results/runs/pipeline_log.jsonl", "results/runs/sequence_log.jsonl",
                      "results/diagnostics/phase2h_host_scheduling", "results/model_smoke"),
              commit_msg="data(2H,2B-2E): phase 2 artifact verification, 2H monitoring session and model smoke tests"),
        Stage("tests_cpu", lambda: py("scripts/run_tests.py", "--tag", "cpu"),
              lambda: verify.tests_ok(RESULTS, "cpu"), est_min=5),
        Stage("tests_gpu", lambda: py("scripts/run_tests.py", "--tag", "gpu"),
              lambda: verify.tests_ok(RESULTS, "gpu"), est_min=8, gpu=True,
              env={"LLMLAB_RUN_GPU_TESTS": "1"}, requires=("tests_cpu",)),
        Stage("mon_2H_clean", lambda: py("scripts/run_clean_2h_monitor.py"),
              lambda: verify.clean_2h_ok(H2_DIR), est_min=75, gpu=True),
        Stage("an_2H_clean", lambda: py("-m", "llmlab.diagnostics.host_scheduling", "analyse", str(clean_2h_session())),
              lambda: verify.clean_2h_analysed(H2_DIR), est_min=5, requires=("mon_2H_clean",),
              commit=("results/diagnostics/phase2h_host_scheduling", "docs/integrity", "docs/protocols"),
              commit_msg="data(2H): clean monitoring session and registered analysis; earlier session annotated as exploratory"),
        Stage("deps_evals", lambda: py("scripts/install_eval_deps.py"),
              lambda: json_ok(RESULTS / "environment" / "eval_dependencies.json", lambda d: d.get("all_importable") is True),
              est_min=10, commit=("results/environment", "docs/overnight_checkpoint.md"),
              commit_msg="chore(evals): record optional evaluation dependency versions (lockfile unchanged)"),
        Stage("tests_after_deps", lambda: py("scripts/run_tests.py", "--tag", "after_deps"),
              lambda: verify.tests_ok(RESULTS, "after_deps"), est_min=5, requires=("deps_evals",),
              commit=("results/tests",), commit_msg="test: full suite before and after the evaluation dependency install"),
        Stage("fetch_datasets", lambda: py("scripts/fetch_datasets.py"),
              lambda: json_ok(RESULTS / "evals" / "dataset_fetch.json", lambda d: d.get("all_ok") is True), est_min=20,
              requires=("deps_evals",)),
        Stage("freeze_pools", lambda: py("scripts/freeze_pools.py"),
              lambda: verify.pools_ok(RESULTS / "evals" / "pool_verification.json"),
              est_min=5, requires=("fetch_datasets",),
              commit=("results/evals/dataset_fetch.json", "results/evals/samples", "results/evals/pool_verification.json"),
              commit_msg="data(phase3): fetch pinned datasets; freeze and verify dev/pilot/confirmatory pools"),
        Stage("ifeval_reference", lambda: py("-m", "llmlab.evals.ifeval_validate", "--synthetic", "--scan-dataset",
                                             "--out", str(RESULTS / "evals" / "ifeval_validation")),
              lambda: verify.ifeval_agreement_ok(RESULTS / "evals" / "ifeval_validation" / "agreement_synthetic.json"),
              est_min=8, requires=("deps_evals", "freeze_pools"),
              commit=("results/evals/ifeval_validation",),
              commit_msg="data(phase3): IFEval agreement against the vendored official reference (synthetic edge cases)"),
        Stage("numerics_2df", lambda: py("-m", "llmlab.confirmatory.attention_numerics", "collect", str(D2F_RUN)),
              lambda: verify.numerics_collection_ok(D2F_RUN), est_min=70, gpu=True,
              requires=("fetch_datasets", "freeze_pools")),
        Stage("numerics_2df_analyse", lambda: py("-m", "llmlab.confirmatory.attention_numerics", "analyse", str(D2F_RUN)),
              lambda: verify.numerics_analysis_ok(D2F_RUN), est_min=5, requires=("numerics_2df",),
              commit=("results/confirmatory/phase2d_backends", "results/evals/samples"),
              commit_msg="data(2D-F): registered numerical agreement and downstream accuracy"),
    ]
    for model, quant, thinking, est in PILOTS:
        name = f"pilot_{model}_{quant}" + (f"_think-{thinking}" if thinking else "")
        cmd = ["-m", "llmlab.evals.pilot", "run", "--model", model, "--datasets", ",".join(DATASETS),
               "--n", str(PILOT_N), "--pool", "pilot", "--quantization", quant]
        if thinking:
            cmd += ["--thinking", thinking]
        stages.append(Stage(name, lambda c=cmd: py(*c),
                            lambda m=model, t=thinking: verify.pilot_ok(PILOT_DIR, m, t, DATASETS, PILOT_N),
                            est_min=est, gpu=True, requires=("freeze_pools", "ifeval_reference"),
                            commit=("results/evals/pilot",),
                            commit_msg=f"data(phase3): exploratory pilot evaluation, {model} {quant}" + (f" thinking={thinking}" if thinking else "")))
    def report_evidence() -> tuple[Path, ...]:
        """Evidence the figures must not predate; read at verification time, not at build time."""
        pilots = sorted(PILOT_DIR.glob("*/summary.json")) if PILOT_DIR.exists() else []
        return (D2F_RUN / "numerics" / "numerics_summary.json", *pilots)

    stages.append(Stage("reports", lambda: py("-m", "llmlab.reporting.checkpoint_figures", "--out", str(FIGURES)),
                        lambda: verify.figures_ok(FIGURES, evidence=report_evidence()), est_min=10,
                        commit=("results/reports",), commit_msg="report: consolidated figures from measured evidence"))
    return stages


def main() -> int:
    from llmlab.benchlock import BenchmarkLockError, acquire

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--deadline", required=True,
                    help="UTC stop time, e.g. 2026-12-25T01:30Z (07:00 IST). Must be in the future.")
    ap.add_argument("--only", default="", help="comma-separated stage names to consider")
    ap.add_argument("--pipeline-launch", default="",
                    help="launch id of a pipeline to wait for; omit when no pipeline is running")
    ap.add_argument("--wait-pipeline-hours", type=float, default=5.0)
    args = ap.parse_args()
    deadline = parse_deadline(args.deadline)
    minutes_left = (deadline - now()) / 60
    if minutes_left < MIN_RUNTIME_MIN:
        print(f"ERROR: deadline {args.deadline} leaves {minutes_left:.0f} min, below the {MIN_RUNTIME_MIN} min "
              f"minimum; every stage would be skipped. Pass a later --deadline.", file=sys.stderr)
        return 2
    launch = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    driver = Driver(launch, deadline, pipeline_launch=args.pipeline_launch or None)
    try:
        lock = acquire("overnight", name="overnight")
    except BenchmarkLockError as error:
        driver.log("overnight_launch_blocked", reason=str(error)[:300])
        print(f"ERROR: {error}", file=sys.stderr)
        return 7
    try:
        if driver.pipeline_launch:
            driver.log("waiting_for_pipeline", pipeline_launch=driver.pipeline_launch)
            outcome = driver.wait_for_pipeline(limit_s=args.wait_pipeline_hours * 3600)
            if not outcome["finished"]:
                driver.log("overnight_end", verified=[], failed=[], blocked=[],
                           skipped=["all: pipeline did not finish in time"], states={})
                return 3
        stages = build_stages(driver)
        if args.only:
            wanted = set(args.only.split(","))
            unknown = wanted - {s.name for s in stages}
            if unknown:
                print(f"ERROR: unknown stage names: {sorted(unknown)}", file=sys.stderr)
                return 2
            stages = [s for s in stages if s.name in wanted]
        summary = driver.run(stages)
        checkpoint = subprocess.run(["uv", "run", "python", "scripts/write_overnight_checkpoint.py"], cwd=ROOT,
                                    capture_output=True, text=True)
        driver.log("checkpoint_written", returncode=checkpoint.returncode,
                   tail=(checkpoint.stdout or checkpoint.stderr or "").strip().splitlines()[-3:])
        (RESULTS / "runs" / f"overnight_summary_{launch}.json").write_text(
            json.dumps({"launch": launch, "deadline": args.deadline, **summary}, indent=2), encoding="utf-8")
        driver.git_commit(("docs/overnight_checkpoint.md", "results/runs/overnight_log.jsonl",
                           f"results/runs/overnight_summary_{launch}.json", "SESSION_HANDOFF.md",
                           "RESEARCH_PROGRESS.md"), f"docs: overnight checkpoint ({launch})")
        print(json.dumps(summary, indent=1))
        return 0 if not (summary["failed"] or summary["blocked"]) else 9
    finally:
        lock.release()


if __name__ == "__main__":
    sys.exit(main())
