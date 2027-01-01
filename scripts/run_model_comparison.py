"""Run the registered Phase 3 model comparison (about 2 hours) with the overnight driver's guards.

Usage: uv run python scripts/run_model_comparison.py [--deadline +180]

Protocol: docs/protocols/phase3_model_comparison.md. AC power, GPU temperature, disk, free RAM and the single
GPU-workload lock are checked before each model. Re-running the same command resumes item by item.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import overnight_driver as od  # noqa: E402
from llmlab.confirmatory import model_comparison as mc  # noqa: E402
from llmlab.overnight_verify import json_ok  # noqa: E402

EST_MIN = {mc.MODEL_A: 50, mc.MODEL_B: 80}
RESULT_PATH = "results/confirmatory/phase3_model_comparison"


def build_stages() -> list[od.Stage]:
    module = ("uv", "run", "python", "-m", "llmlab.confirmatory.model_comparison")
    stages = [od.Stage(f"m1_{m}", lambda m=m: [*module, "run", "--model", m], lambda m=m: mc.model_complete(m),
                       est_min=EST_MIN[m], gpu=True, commit=(f"{RESULT_PATH}/{m}",),
                       commit_msg=f"data(phase3): confirmatory comparison M1, {m}")
              for m in (mc.MODEL_A, mc.MODEL_B)]
    stages.append(od.Stage("m1_analyse", lambda: [*module, "analyse"],
                           lambda: json_ok(mc.OUT_DIR / "analysis.json", lambda d: len(d["primary"]) == len(mc.N_ITEMS)),
                           est_min=1, requires=tuple(s.name for s in stages), commit=(RESULT_PATH,),
                           commit_msg="data(phase3): registered analysis of comparison M1"))
    return stages


def main() -> int:
    from llmlab.benchlock import BenchmarkLockError, acquire

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--deadline", default="+180", help="no model is started if its estimate runs past this")
    args = ap.parse_args()
    try:
        commit = mc.check_registered()
    except mc.NotRegistered as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 2
    driver = od.Driver(datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"), od.parse_deadline(args.deadline))
    try:
        lock = acquire("overnight", name="overnight")
    except BenchmarkLockError as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 7
    try:
        driver.log("model_comparison_launch", registered_at=commit)
        summary = driver.run(build_stages())
        print(json.dumps(summary["states"], indent=1))
        return 0 if all(s in od.SATISFIED for s in summary["states"].values()) else 9
    finally:
        lock.release()


if __name__ == "__main__":
    sys.exit(main())
