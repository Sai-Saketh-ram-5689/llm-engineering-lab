"""Run one Phase 2H monitoring session with no agent activity, and annotate the contaminated earlier session.

Why: protocol section 5 requires that while the monitor runs the agent issues no tool calls apart from a sleep-based wait.
The session started by the pipeline at 2026-12-23T17:52:46Z overlapped the agent's preparation of the overnight automation
(file writes and reads between about 17:53Z and 18:15Z), which is exactly the kind of host activity Phase 2H measures.
That session is therefore annotated as contaminated and treated as exploratory, and a clean session is run afterwards
while no agent is active. Nothing is deleted.

Step 0 copies the existing step-0 calibration into the new session directory (same host, unchanged), because the monitor
is analysed together with its calibration.

Usage: uv run python scripts/run_clean_2h_monitor.py [--contaminated 20261223T175208Z]
Exit 0 only if the new session satisfies the complete registered design.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
H2 = ROOT / "results" / "diagnostics" / "phase2h_host_scheduling"
ANNOTATIONS = H2 / "session_annotations.json"
AGENT_WINDOW = {"from": "2026-12-23T17:53:00Z", "to": "2026-12-23T18:20:00Z",
                "activity": ("agent prepared the overnight automation: reading source files and writing new scripts "
                             "(scripts/overnight_driver.py, fetch_datasets.py, freeze_pools.py, run_tests.py, "
                             "install_eval_deps.py, verify_phase2_artifacts.py, write_overnight_checkpoint.py)")}


def sha(path: Path) -> str | None:
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.exists() else None


def annotate(name: str) -> None:
    data = {"annotated": {}}
    if ANNOTATIONS.exists():
        try:
            data = json.loads(ANNOTATIONS.read_text(encoding="utf-8"))
        except ValueError:
            pass
    if name in data.get("annotated", {}):
        return
    d = H2 / name
    data.setdefault("annotated", {})[name] = {
        "classification": "exploratory_only",
        "reason": ("Agent tool calls occurred during monitoring, which protocol section 5 forbids (the agent must be idle apart "
                   "from a sleep-based wait). Host activity is a measured factor in this study, so the session cannot support "
                   "the registered analysis."),
        "agent_activity_window": AGENT_WINDOW,
        "excluded_from": ["registered analysis"],
        "kept_for": ["exploratory comparison with the clean session"],
        "files_sha256": {f: sha(d / f) for f in ("monitor.jsonl", "calibration.json", "analysis.json") if (d / f).exists()},
        "registered": datetime.now(timezone.utc).strftime("%Y-%m-%d"),
    }
    ANNOTATIONS.write_text(json.dumps(data, indent=1), encoding="utf-8")


def main() -> int:
    from llmlab.diagnostics.host_scheduling import monitor_completeness

    ap = argparse.ArgumentParser()
    ap.add_argument("--contaminated", default="20261223T175208Z")
    args = ap.parse_args()
    if (H2 / args.contaminated).exists():
        annotate(args.contaminated)
    source = H2 / args.contaminated / "calibration.json"
    if not source.exists():
        candidates = sorted(H2.glob("*/calibration.json"))
        if not candidates:
            print("no calibration.json found; run 'calibrate' first", file=sys.stderr)
            return 2
        source = candidates[-1]
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out = H2 / stamp
    out.mkdir(parents=True)
    shutil.copy2(source, out / "calibration.json")
    (out / "calibration_source.json").write_text(json.dumps({
        "copied_from": source.parent.name, "sha256": sha(source),
        "reason": "Step-0 calibration reused unchanged (same host, same code path). Reliability is false on this host, so "
                  "placement coefficients are not interpreted (protocol section 4).",
        "clean_session": True,
        "note": "Started with no agent session active; see docs/integrity/2026-12-23_phase2h_agent_activity.md"}, indent=1),
        encoding="utf-8")
    proc = subprocess.run(["uv", "run", "python", "-m", "llmlab.diagnostics.host_scheduling", "monitor", "--out", str(out)],
                          cwd=ROOT, capture_output=True, text=True)
    status = monitor_completeness(out / "monitor.jsonl")
    (out / "completeness.json").write_text(json.dumps({"exit_code": proc.returncode, **status}, indent=1), encoding="utf-8")
    print(json.dumps({"session": stamp, "exit_code": proc.returncode, "complete": status["complete"],
                      "blocks_ended": status["blocks_ended"], "trials": status["trials"],
                      "problems": status["problems"][:4]}, indent=1))
    return 0 if status["complete"] else 1


if __name__ == "__main__":
    sys.exit(main())
