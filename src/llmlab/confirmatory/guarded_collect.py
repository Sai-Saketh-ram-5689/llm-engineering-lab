"""Crash-tolerant launcher for the Phase 2D-F timing study (``attention_backends collect``).

Why: on this machine the process can die with a native access violation (0xC0000005 in ``torch_cpu.dll``) when the
preflight NVML calls and the torch profiler are used in one process (diagnosed 2026-12-22,
``docs/integrity/2026-12-22_phase2d_exit_crash.md``). In the first full run it happened after every observation and
``session_end: complete`` had been written. A study must therefore be judged from its data, not from an exit code.

The guard runs ``collect`` in a child process, then classifies the run from ``raw.jsonl``:

* ``complete``                - last ``session_end`` has status ``complete`` (exit code recorded; a native crash after
                                 completion is flagged ``exit_crash_after_complete``, never discarded).
* ``stopped_ac_power_lost``   - the study's own AC guard fired; not retried (plug in AC, then resume).
* ``incomplete``              - no ``session_end``: the process died mid-study. If it was a native crash and the attempt
                                 added records, ``collect --resume DIR`` is run (existing checkpoint mechanism), up to
                                 ``MAX_ATTEMPTS``. A crash with no progress is not repeated.

Every attempt is appended to ``<run dir>/guard_attempts.jsonl``. Observations are never deleted or rewritten.

Usage:  uv run python -m llmlab.confirmatory.guarded_collect [--resume DIR]     (last output line: the run directory)
Exit codes: 0 complete, 6 AC power lost, 8 incomplete after bounded recovery.
"""

from __future__ import annotations

import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

ROOT = Path(__file__).resolve().parents[3]
OUT_ROOT = ROOT / "results" / "confirmatory" / "phase2d_backends"
MAX_ATTEMPTS = 2
NATIVE_CRASH_CODES = {0xC0000005: "access violation", 0xC0000409: "stack buffer overrun", 0xC000001D: "illegal instruction",
                      0xC0000374: "heap corruption", 139: "SIGSEGV (POSIX)"}


def exit_description(code: int) -> dict[str, Any]:
    unsigned = code & 0xFFFFFFFF
    native = unsigned in NATIVE_CRASH_CODES or code in NATIVE_CRASH_CODES or unsigned >= 0xC0000000
    return {"exit_code": code, "hex": hex(unsigned), "native_crash": native,
            "meaning": NATIVE_CRASH_CODES.get(unsigned, NATIVE_CRASH_CODES.get(code, "native fault" if native else "ok" if code == 0 else "error exit"))}


def read_records(raw: Path) -> tuple[list[dict[str, Any]], int]:
    """Parse ``raw.jsonl``; a torn or corrupt line is counted, never raised on (recovery of completed observations)."""
    records, bad = [], 0
    if raw.exists():
        for line in raw.read_text(encoding="utf-8", errors="replace").splitlines():
            if not line.strip():
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                bad += 1
    return records, bad


def classify_run(run_dir: Path) -> dict[str, Any]:
    records, bad = read_records(run_dir / "raw.jsonl")
    ends = [r for r in records if r.get("type") == "session_end"]
    blocks_done = sorted({r["block"] for r in records if r.get("type") == "block_end"})
    status = "incomplete"
    if ends:
        last = ends[-1].get("status")
        status = "complete" if last == "complete" else ("stopped_ac_power_lost" if last == "stopped_ac_power_lost" else f"stopped:{last}")
    return {"status": status, "records": len(records), "unparsable_lines": bad, "blocks_done": blocks_done,
            "post_complete": any(r.get("type") == "post_complete" for r in records),
            "session_starts": sum(r.get("type") == "session_start" for r in records)}


def _new_dir(before: set[str]) -> Path | None:
    after = sorted(p for p in OUT_ROOT.glob("*") if p.is_dir() and p.name not in before)
    return after[-1] if after else None


def default_runner(cmd: list[str]) -> tuple[int, str]:
    p = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    return p.returncode, (p.stdout or "") + (p.stderr or "")


def guarded_collect(resume: Path | None = None, *, runner: Callable[[list[str]], tuple[int, str]] = default_runner,
                    max_attempts: int = MAX_ATTEMPTS, out_root: Path | None = None) -> dict[str, Any]:
    global OUT_ROOT
    if out_root is not None:
        OUT_ROOT = out_root
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    run_dir = resume
    attempts: list[dict[str, Any]] = []
    for attempt in range(max_attempts):
        before = {p.name for p in OUT_ROOT.glob("*")}
        records_before = classify_run(run_dir)["records"] if run_dir else 0
        cmd = [sys.executable, "-m", "llmlab.confirmatory.attention_backends", "collect"]
        if run_dir:
            cmd += ["--resume", str(run_dir)]
        code, output = runner(cmd)
        run_dir = run_dir or _new_dir(before)
        if run_dir is None:
            attempts.append({"attempt": attempt, **exit_description(code), "note": "no run directory was created"})
            return {"status": "failed_before_output", "run_dir": None, "attempts": attempts}
        info = classify_run(run_dir)
        rec = {"t": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "attempt": attempt, "resumed": bool(resume or attempt),
               **exit_description(code), "classification": info["status"], "records_before": records_before,
               "records_after": info["records"], "blocks_done": info["blocks_done"], "output_tail": output.strip().splitlines()[-3:]}
        attempts.append(rec)
        with (run_dir / "guard_attempts.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(rec) + "\n")
        if info["status"] == "complete":
            return {"status": "complete", "run_dir": str(run_dir), "exit_crash_after_complete": code != 0,
                    "attempts": attempts}
        if info["status"].startswith("stopped"):
            return {"status": info["status"], "run_dir": str(run_dir), "attempts": attempts}
        progressed = info["records"] > records_before
        if not (exit_description(code)["native_crash"] and progressed):
            break  # not a native crash, or no progress: do not repeat a failing configuration blindly
    return {"status": "incomplete", "run_dir": str(run_dir), "attempts": attempts}


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    resume = Path(args[args.index("--resume") + 1]) if "--resume" in args else None
    result = guarded_collect(resume)
    print(json.dumps({k: v for k, v in result.items() if k != "attempts"} | {"n_attempts": len(result["attempts"])}))
    if result.get("run_dir"):
        print(result["run_dir"])
    return {"complete": 0, "stopped_ac_power_lost": 6}.get(result["status"], 8)


if __name__ == "__main__":
    sys.exit(main())
