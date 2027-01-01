"""Output verifiers for the overnight driver: evidence checks, not existence checks.

The overnight run of 2026-12-23 showed why these must be strict. Three stages were recorded as
successful on the strength of a file that existed:

* ``numerics_2df_analyse`` wrote ``numerics_summary.json`` while *no* observation had been collected
  (``H-D5: {"status": "numerics incomplete"}``, every ``n_prompts`` zero). The verifier only checked that
  the JSON parsed, so an empty analysis counted as a result and was committed as one.
* ``ifeval_reference`` exited non-zero with ``passed: false`` (98.53% agreement, two disagreements). The
  verifier only checked that the key ``instruction_level_agreement`` was present, so a failed reference
  comparison counted as evaluator acceptance.
* the seven pilot stages were verified by the presence of a run directory, which is created before the
  first item is generated.

Every function here returns ``(ok, evidence_or_reason)``: ``ok`` only when the registered observations
are present and internally consistent, and the reason names what is missing.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable

# Registered Phase 2D-F numerics design (llmlab.confirmatory.attention_numerics).
TF_LENGTHS = (512, 2048, 4096)
TF_DOCS_PER_L = 8
GREEDY_DOCS_PER_L = 16
TF_ARMS_SDPA = ("sdpa_default", "sdpa_math", "sdpa_cudnn", "sdpa_math_reduced")
GEN_ARMS_SDPA = ("sdpa_default", "sdpa_cudnn")
NUMERICS_STAGES = ("ref32", "eager", "sdpa")
DOWNSTREAM_TASKS = ("arc_easy_val", "boolq_long")

Result = tuple[bool, str]


def jload(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rows.append(json.loads(line))
        except ValueError:
            continue  # a torn final line from a killed process; counted as absent, never as a record
    return rows


def json_ok(path: Path, check: Callable[[Any], bool] = lambda d: True, what: str = "content check") -> Result:
    """True only when the file parses *and* satisfies ``check``. Invalid JSON is never a success."""
    try:
        data = jload(path)
    except (OSError, ValueError) as error:
        return False, f"{path}: {type(error).__name__}: {error}"[:300]
    try:
        if not check(data):
            return False, f"{path}: {what} failed"
    except (KeyError, TypeError, ValueError, AttributeError) as error:
        return False, f"{path}: {what} raised {type(error).__name__}: {error}"[:300]
    return True, str(path)


def tests_ok(results_dir: Path, tag: str) -> Result:
    return json_ok(results_dir / "tests" / f"{tag}.json", lambda d: d.get("ok") is True,
                   "test run reported failures or errors")


def pools_ok(path: Path) -> Result:
    """The structural pool verification must pass every check, not merely have been attempted."""
    return json_ok(path, lambda d: d.get("all_ok") is True, "pool verification reported problems")


def ifeval_agreement_ok(path: Path) -> Result:
    """Evaluator acceptance requires the registered pass rule, not the presence of an agreement number."""
    ok, why = json_ok(path, lambda d: d.get("passed") is True, "reference agreement did not pass")
    if ok:
        return ok, why
    try:
        data = jload(path)
    except (OSError, ValueError):
        return ok, why
    agree = data.get("instruction_level_agreement") or {}
    return False, (f"{path}: passed={data.get('passed')}, {data.get('n_disagreements')} disagreements, "
                   f"strict={agree.get('strict')}, loose={agree.get('loose')}")


def numerics_collection_ok(run_dir: Path) -> Result:
    """Raw Phase 2D-F numerical observations covering the registered matrix.

    A summary file proves nothing about collection: this checks the stage markers and the three raw
    record files, and that every (arm, length) cell of the registered design carries observations.
    """
    out = run_dir / "numerics"
    missing_stages = [s for s in NUMERICS_STAGES if not (out / f"stage_{s}.done").exists()]
    if missing_stages:
        return False, f"{out}: collection stages not complete: {missing_stages}"
    tf, greedy, down = jsonl(out / "teacher_forced.jsonl"), jsonl(out / "greedy.jsonl"), jsonl(out / "downstream.jsonl")
    if not tf or not greedy or not down:
        return False, (f"{out}: raw records missing (teacher_forced={len(tf)}, greedy={len(greedy)}, "
                       f"downstream={len(down)})")
    problems: list[str] = []
    tf_cells = {(r.get("arm"), r.get("L")) for r in tf}
    for arm in TF_ARMS_SDPA:
        for length in TF_LENGTHS:
            if (arm, length) not in tf_cells:
                problems.append(f"teacher_forced missing {arm} L={length}")
    for arm in ("eager",) + GEN_ARMS_SDPA:
        for length in TF_LENGTHS:
            n = sum(1 for r in greedy if r.get("arm") == arm and r.get("L") == length)
            if n < GREEDY_DOCS_PER_L:
                problems.append(f"greedy {arm} L={length}: {n} of {GREEDY_DOCS_PER_L} documents")
    for task in DOWNSTREAM_TASKS:
        for arm in ("eager",) + GEN_ARMS_SDPA:
            if not any(r.get("task") == task and r.get("arm") == arm for r in down):
                problems.append(f"downstream missing {task}/{arm}")
    if problems:
        return False, f"{out}: {len(problems)} gaps in the registered matrix, e.g. {problems[:3]}"
    return True, (f"{out}: {len(tf)} teacher-forced, {len(greedy)} greedy and {len(down)} downstream records "
                  f"over {len(tf_cells)} cells")


def numerics_analysis_ok(run_dir: Path) -> Result:
    """The analysis counts only when it rests on a complete collection and actually evaluated H-D5."""
    path = run_dir / "numerics" / "numerics_summary.json"
    ok, why = json_ok(path)
    if not ok:
        return ok, why
    data = jload(path)
    if data.get("stages_complete") is not True:
        return False, f"{path}: stages_complete is {data.get('stages_complete')}"
    hd5 = data.get("H-D5") or {}
    if "status" in hd5 or not hd5.get("tasks"):
        return False, f"{path}: H-D5 not evaluated ({hd5.get('status', 'no tasks')})"
    missing = [t for t in DOWNSTREAM_TASKS if not (hd5["tasks"].get(t) or {}).get("n_paired")]
    if missing:
        return False, f"{path}: H-D5 has no paired observations for {missing}"
    empty_greedy = [k for k, v in (data.get("greedy") or {}).items() if not v.get("n_prompts")]
    if empty_greedy:
        return False, f"{path}: greedy comparison empty for {empty_greedy[:3]}"
    return True, f"{path}: H-D5 decisions {[(t, hd5['tasks'][t].get('decision')) for t in DOWNSTREAM_TASKS]}"


def pilot_runs(pilot_dir: Path, model: str, thinking: str | None, pool: str = "pilot") -> list[Path]:
    """Pilot run directories matching model, thinking mode and pool, read from run.json (never the name)."""
    found = []
    for run_dir in sorted(pilot_dir.glob("*")) if pilot_dir.exists() else []:
        meta_path = run_dir / "run.json"
        if not meta_path.exists():
            continue
        try:
            meta = jload(meta_path)
        except (OSError, ValueError):
            continue
        if meta.get("model") != model or meta.get("pool") != pool:
            continue
        # run.json records 'mode': default | thinking | non_thinking.
        want_mode = "default" if thinking is None else ("thinking" if thinking == "on" else "non_thinking")
        if meta.get("mode") != want_mode:
            continue
        found.append(run_dir)
    return found


def pilot_ok(pilot_dir: Path, model: str, thinking: str | None, datasets: tuple[str, ...], n: int,
             pool: str = "pilot", min_valid_fraction: float = 0.8) -> Result:
    """A pilot counts as complete only with the expected valid records for every dataset.

    Checks each candidate run directory for ``summary.json`` and, per dataset, ``n`` records with unique
    item IDs of which at least ``min_valid_fraction`` have ``status == "ok"``. A run that errored on every
    item is preserved as evidence but is not a completed pilot.
    """
    candidates = pilot_runs(pilot_dir, model, thinking, pool)
    if not candidates:
        return False, f"no {pool} run directory for {model} thinking={thinking}"
    reasons = []
    for run_dir in sorted(candidates, reverse=True):
        problems = []
        if not (run_dir / "summary.json").exists():
            problems.append("no summary.json")
        for key in datasets:
            recs = jsonl(run_dir / f"{key}.jsonl")
            if len(recs) < n:
                problems.append(f"{key}: {len(recs)} of {n} records")
                continue
            if len({r.get("item_id") for r in recs}) != len(recs):
                problems.append(f"{key}: duplicate item IDs")
            n_ok = sum(1 for r in recs if r.get("status") == "ok")
            if n_ok < min_valid_fraction * n:
                problems.append(f"{key}: {n_ok} of {n} records with status ok")
            if any(r.get("sample_pool") not in (None, pool) for r in recs):
                problems.append(f"{key}: records from another sample pool")
        if not problems:
            return True, str(run_dir)
        reasons.append(f"{run_dir.name}: {'; '.join(problems[:4])}")
    return False, " | ".join(reasons)[:300]


def clean_2h_session(base: Path) -> Path | None:
    """Newest 2H monitoring session run with no agent active that satisfies the full registered design."""
    for run_dir in sorted(base.glob("*"), reverse=True) if base.exists() else []:
        source, completeness = run_dir / "calibration_source.json", run_dir / "completeness.json"
        if not (source.exists() and completeness.exists()):
            continue
        try:
            if jload(source).get("clean_session") is True and jload(completeness).get("complete") is True:
                return run_dir
        except (OSError, ValueError, AttributeError):
            continue
    return None


def clean_2h_ok(base: Path) -> Result:
    session = clean_2h_session(base)
    return (True, str(session)) if session else (False, "no clean, complete 2H monitoring session")


def clean_2h_analysed(base: Path) -> Result:
    session = clean_2h_session(base)
    if session is None:
        return False, "no clean, complete 2H session to analyse"
    return json_ok(session / "analysis.json", lambda d: isinstance(d.get("n_trials"), int) and d["n_trials"] > 0,
                   "analysis has no trials")


def figures_ok(figures_dir: Path, minimum: int = 1, evidence: tuple[Path, ...] = ()) -> Result:
    """Figures must exist and not be older than the evidence they are drawn from.

    Without the staleness check a report stage stays "verified" after new measurements arrive, and the
    checkpoint keeps pointing at figures that predate them.
    """
    if not figures_dir.exists():
        return False, f"{figures_dir}: not created"
    pngs = sorted(figures_dir.glob("*.png"))
    if len(pngs) < minimum:
        return False, f"{figures_dir}: {len(pngs)} figures, expected at least {minimum}"
    newest_figure = max(p.stat().st_mtime for p in pngs)
    stale = [p for p in evidence if p.exists() and p.stat().st_mtime > newest_figure]
    if stale:
        return False, (f"{figures_dir}: figures predate {len(stale)} evidence file(s), e.g. "
                       f"{stale[0].name}; regenerate the report")
    return True, f"{figures_dir}: {len(pngs)} figures"
