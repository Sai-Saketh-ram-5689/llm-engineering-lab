"""Verify every Phase 2 artifact against its files (read-only; nothing is modified or deleted).

Checks per phase: run status, measured trial counts, duplicate trial keys, unparsable lines, pair completeness (2E),
registered-design completeness (2H), quarantine and interrupted-session registries, presence of the registered analysis
outputs, and the SHA-256 of the key derived artifacts. Writes results/verification/phase2_artifacts.json.

Usage: uv run python scripts/verify_phase2_artifacts.py
Exit 0 always for a report-only check unless the report itself cannot be written; ``all_ok`` in the file is the verdict.
"""

from __future__ import annotations

import collections
import hashlib
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
RESULTS = ROOT / "results"
RUNS = RESULTS / "runs"


def sha(path: Path) -> str | None:
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.exists() else None


def run_summary(d: Path) -> dict:
    recs, bad = [], 0
    trials = d / "trials.jsonl"
    if trials.exists():
        for line in trials.read_text(encoding="utf-8", errors="replace").splitlines():
            if line.strip():
                try:
                    recs.append(json.loads(line))
                except json.JSONDecodeError:
                    bad += 1
    measured = [r for r in recs if r.get("record_type") == "measured"]
    keys = collections.Counter(r.get("trial_key") for r in measured)
    status = None
    if (d / "status.json").exists():
        status = json.loads((d / "status.json").read_text(encoding="utf-8")).get("status")
    out = {"status": status, "records": len(recs), "measured": len(measured),
           "statuses": dict(collections.Counter(r.get("status") for r in measured)),
           "unparsable_lines": bad, "duplicate_trial_keys": sum(1 for v in keys.values() if v > 1)}
    if "kv_cache" in d.name:
        slots: dict[tuple, set] = collections.defaultdict(set)
        for r in measured:
            c = r["condition"]
            slots[(r["model"], r["load_config"], c["input_tokens"], c["output_tokens"], c["batch_size"], r["repetition"])].add(
                bool(c["use_cache"]))
        out["pairs_complete"] = sum(1 for v in slots.values() if len(v) == 2)
        out["pairs_total"] = len(slots)
    return out


def main() -> int:
    from llmlab.confirmatory.guarded_collect import classify_run
    from llmlab.diagnostics.host_scheduling import monitor_completeness

    quarantine = json.loads((RUNS / "quarantine.json").read_text(encoding="utf-8"))["quarantined"]
    report: dict[str, object] = {"at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "phases": {}, "problems": []}
    problems: list[str] = []

    # ---- 2B, 2C, 2E from the run store
    groups = {"2B": "confirm_batch_scaling", "2C": "oversub_context_2c", "2E": "kv_cache_2e"}
    for phase, token in groups.items():
        runs = {}
        for d in sorted(p for p in RUNS.iterdir() if p.is_dir() and token in p.name):
            info = run_summary(d)
            info["quarantined"] = d.name in quarantine
            if info["quarantined"]:
                info["quarantine_reason"] = quarantine[d.name]["reason"][:160]
            runs[d.name] = info
            if not info["quarantined"]:
                if info["unparsable_lines"] or info["duplicate_trial_keys"]:
                    problems.append(f"{phase}/{d.name}: {info['unparsable_lines']} unparsable, {info['duplicate_trial_keys']} duplicate keys")
                if info.get("pairs_total") and info["pairs_complete"] != info["pairs_total"]:
                    problems.append(f"{phase}/{d.name}: {info['pairs_complete']}/{info['pairs_total']} complete pairs")
        report["phases"][phase] = {"runs": runs}  # type: ignore[index]
    measured_2b = sum(v["measured"] for k, v in report["phases"]["2B"]["runs"].items())  # type: ignore[index]
    report["phases"]["2B"]["total_measured_trials"] = measured_2b  # type: ignore[index]
    if measured_2b != 540:
        problems.append(f"2B: {measured_2b} measured trials, expected 540")
    for phase, rel in (("2B", "confirmatory/phase2b_batch_scaling/analysis.json"),
                       ("2C", None), ("2E", None)):
        if rel:
            p = RESULTS / rel
            report["phases"][phase]["analysis"] = {"path": rel, "sha256": sha(p)}  # type: ignore[index]
            if not p.exists():
                problems.append(f"{phase}: missing {rel}")
    for phase, pattern in (("2C", "derived/capacity_2c.json"), ("2E", "derived/kv_cache_2e.json")):
        found = {}
        for name in report["phases"][phase]["runs"]:  # type: ignore[index]
            p = RUNS / name / pattern
            if p.exists():
                found[name] = sha(p)
        report["phases"][phase]["analysis"] = {"pattern": pattern, "files": found}  # type: ignore[index]
        if not found:
            problems.append(f"{phase}: no {pattern} found")
    cap = RUNS / "20261221T163201Z_oversub_context_2c_72b785" / "derived" / "capacity_2c.json"
    if cap.exists():
        c = json.loads(cap.read_text(encoding="utf-8"))
        bad = [p["L"] for g in c["groups"].values() for p in g["per_length"] if not isinstance(p.get("practical"), bool)]
        report["phases"]["2C"]["practical_field_complete"] = not bad  # type: ignore[index]
        report["phases"]["2C"]["H-C1_holds"] = c.get("H-C1_holds")  # type: ignore[index]
        if bad:
            problems.append(f"2C: lengths without a practical field: {bad}")

    # ---- 2D-F
    d2f: dict[str, object] = {"runs": {}}
    base = RESULTS / "confirmatory" / "phase2d_backends"
    for d in sorted(p for p in base.glob("*") if p.is_dir()) if base.exists() else []:
        info = classify_run(d)
        recs = [json.loads(x) for x in (d / "raw.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
        counts = collections.Counter(r.get("type") for r in recs)
        info["record_types"] = dict(counts)
        info["non_ok_statuses"] = dict(collections.Counter(r.get("status") for r in recs if r.get("status") not in (None, "ok")))
        info["analysis_present"] = (d / "derived" / "attention_backends.json").exists()
        info["numerics_present"] = (d / "numerics" / "numerics_summary.json").exists()
        if (d / "guard_attempts.jsonl").exists():
            info["guard_attempts"] = [json.loads(x) for x in (d / "guard_attempts.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
        d2f["runs"][d.name] = info  # type: ignore[index]
    complete = [n for n, i in d2f["runs"].items() if i["status"] == "complete"]  # type: ignore[union-attr]
    d2f["complete_runs"] = complete
    if not complete:
        problems.append("2D-F: no complete timing run")
    report["phases"]["2D-F"] = d2f  # type: ignore[index]

    # ---- 2H
    h2: dict[str, object] = {"sessions": {}}
    hbase = RESULTS / "diagnostics" / "phase2h_host_scheduling"
    interrupted = {}
    reg = hbase / "interrupted_sessions.json"
    if reg.exists():
        interrupted = json.loads(reg.read_text(encoding="utf-8")).get("interrupted", {})
    annotations = {}
    ann = hbase / "session_annotations.json"
    if ann.exists():
        annotations = json.loads(ann.read_text(encoding="utf-8")).get("annotated", {})
    for d in sorted(p for p in hbase.glob("*") if p.is_dir()) if hbase.exists() else []:
        s: dict[str, object] = {"registered_interrupted": d.name in interrupted}
        if (d / "monitor.jsonl").exists():
            s.update(monitor_completeness(d / "monitor.jsonl"))
        else:
            s["complete"] = False
            s["problems"] = ["no monitor.jsonl"]
        if (d / "calibration.json").exists():
            cal = json.loads((d / "calibration.json").read_text(encoding="utf-8"))
            ev = cal.get("evaluation", {})
            s["calibration"] = {k: ev.get(k) for k in ("heterogeneous", "stable_fraction", "discriminates", "reliable")}
        s["analysis_present"] = (d / "analysis.json").exists()
        s["annotated_exploratory"] = d.name in annotations
        if d.name in annotations:
            s["annotation_reason"] = annotations[d.name]["reason"][:160]
        if (d / "calibration_source.json").exists():
            s["clean_session"] = (json.loads((d / "calibration_source.json").read_text(encoding="utf-8"))
                                  .get("clean_session") is True)
        h2["sessions"][d.name] = s  # type: ignore[index]
    good = [n for n, s in h2["sessions"].items() if s.get("complete") and not s.get("registered_interrupted")
            and not s.get("annotated_exploratory")]  # type: ignore[union-attr]
    h2["complete_sessions"] = good
    # Protocol section 5 additionally requires that no agent was active during monitoring, which only a
    # session started by the detached runner records (calibration_source.json: clean_session).
    eligible = [n for n in good if h2["sessions"][n].get("clean_session") is True]  # type: ignore[index]
    h2["registered_eligible_sessions"] = eligible
    h2["registered_session"] = eligible[-1] if eligible else None
    h2["excluded_sessions"] = {
        n: ("annotated exploratory" if s.get("annotated_exploratory") else
            "interrupted" if s.get("registered_interrupted") else
            "incomplete" if not s.get("complete") else
            "not recorded as agent-idle (protocol section 5)")
        for n, s in h2["sessions"].items() if n not in eligible}  # type: ignore[union-attr]
    if h2["registered_session"]:
        session = h2["sessions"][h2["registered_session"]]  # type: ignore[index]
        h2["registered_analysis_present"] = session.get("analysis_present")
        if not session.get("analysis_present"):
            problems.append(f"2H: registered session {h2['registered_session']} has no analysis.json")
    h2["note"] = ("Calibration reliability is false on this host (stable fraction below 0.8 and P/E rates do not separate): "
                  "per protocol section 4 the placement coefficients are not interpreted.")
    if not good:
        problems.append("2H: no monitoring session satisfies the complete registered design")
    elif not eligible:
        problems.append("2H: every complete session is excluded from the registered analysis; "
                        "no session is recorded as having run with no agent active")
    report["phases"]["2H"] = h2  # type: ignore[index]

    # ---- provenance
    git = {}
    for name, cmd in (("head", ["git", "rev-parse", "--short", "HEAD"]), ("count", ["git", "rev-list", "--count", "HEAD"]),
                      ("dirty", ["git", "status", "--porcelain"])):
        p = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=120)
        git[name] = p.stdout.strip() if name != "dirty" else len([l for l in p.stdout.splitlines() if l.strip()])
    trailers = subprocess.run(["git", "log", "--format=%B"], cwd=ROOT, capture_output=True, text=True, timeout=180)
    git["commits_with_ai_trailers_recent"] = sum(1 for l in trailers.stdout.splitlines() if "Co-Authored-By: Claude" in l)
    report["git"] = git
    report["quarantined_runs"] = list(quarantine)
    report["interrupted_2h_sessions"] = list(interrupted)
    report["problems"] = problems
    report["all_ok"] = not problems
    out = RESULTS / "verification"
    out.mkdir(parents=True, exist_ok=True)
    (out / "phase2_artifacts.json").write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    print(json.dumps({"all_ok": not problems, "problems": problems[:10], "2B_trials": measured_2b,
                      "2DF_complete": complete, "2H_complete": good}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
