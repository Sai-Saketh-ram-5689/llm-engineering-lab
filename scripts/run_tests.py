"""Run the test suite and record a machine-readable result (used by the overnight driver).

Usage: uv run python scripts/run_tests.py --tag cpu
Set LLMLAB_RUN_GPU_TESTS=1 in the environment to include the opt-in GPU integration test.
Writes results/tests/<tag>.json; exit 0 only if the suite reports OK.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    args = ap.parse_args()
    t0 = time.time()
    proc = subprocess.run(["uv", "run", "python", "-m", "unittest", "discover", "-s", "tests", "-v"],
                          cwd=ROOT, capture_output=True, text=True)
    out = (proc.stdout or "") + (proc.stderr or "")
    ran = re.search(r"Ran (\d+) tests? in ([\d.]+)s", out)
    skipped = re.search(r"skipped=(\d+)", out)
    failures = re.search(r"failures=(\d+)", out)
    errors = re.search(r"errors=(\d+)", out)
    ok = bool(re.search(r"^OK(\s|$)", out, re.M)) and proc.returncode == 0
    result = {"tag": args.tag, "at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
              "gpu_tests_enabled": __import__("os").environ.get("LLMLAB_RUN_GPU_TESTS") == "1",
              "ok": ok, "returncode": proc.returncode, "minutes": round((time.time() - t0) / 60, 2),
              "tests_run": int(ran.group(1)) if ran else None,
              "skipped": int(skipped.group(1)) if skipped else 0,
              "failures": int(failures.group(1)) if failures else 0,
              "errors": int(errors.group(1)) if errors else 0,
              "failed_tests": re.findall(r"^(?:FAIL|ERROR): (\S+)", out, re.M)[:40],
              "skipped_tests": re.findall(r"^(\S+) \.\.\. skipped", out, re.M)[:40]}
    out_dir = ROOT / "results" / "tests"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"{args.tag}.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    (out_dir / f"{args.tag}.log").write_text(out, encoding="utf-8")
    print(json.dumps({k: result[k] for k in ("tag", "ok", "tests_run", "skipped", "failures", "errors", "failed_tests")}))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
