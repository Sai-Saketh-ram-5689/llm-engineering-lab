"""Run registered experiments one at a time, with environmental gates between steps.

Each step runs in a fresh process (independent CUDA and model initialization). Before a step:

* AC power must be connected (waits up to ``--ac-wait-min``, then stops).
* GPU temperature must be <= the step's start limit (waits up to 30 min).
* A minimum idle gap after the previous step (2B sessions: 600 s, per protocol).
* Free disk and available RAM are logged.

Completed runs (status ``completed`` / ``completed_with_missing``) are skipped.
Interrupted or aborted runs are resumed with ``--resume``. The sequence stops at
the first step that exits with an abort or failure; observations are never deleted.

Usage::

    uv run python scripts/run_confirmatory_sequence.py [--only 2B,2B-profile,2C,2E]
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RUNS = ROOT / "results" / "runs"
DIAG = ROOT / "results" / "diagnostics"
LOG = RUNS / "sequence_log.jsonl"

MANUAL = [
    "vendor_performance_mode=HP OMEN Command Center running; profile not inspected",
    "background_workload=VS Code, Chrome (idle), Claude Code session; no other GPU compute",
]

STEPS = [
    # (phase, kind, target, start_temp_c, idle_gap_s)
    ("2B", "perf", "configs/experiments/confirm_batch_scaling_s1.yaml", 60, 0),
    ("2B", "perf", "configs/experiments/confirm_batch_scaling_s2.yaml", 60, 600),
    ("2B", "perf", "configs/experiments/confirm_batch_scaling_s3.yaml", 60, 600),
    ("2B-profile", "profile", "phase2b_profile", 60, 300),
    ("2C", "perf", "configs/experiments/oversub_context_2c.yaml", 60, 300),
    ("2E", "perf", "configs/experiments/kv_cache_2e_05b_fp16.yaml", 60, 300),
    ("2E", "perf", "configs/experiments/kv_cache_2e_15b_nf4.yaml", 60, 300),
]


def now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def log(event: str, **fields) -> None:
    record = {"t": now(), "event": event, **fields}
    print(json.dumps(record), flush=True)
    with LOG.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record) + "\n")


def ac_power() -> bool | None:
    import psutil

    b = psutil.sensors_battery()
    return None if b is None else bool(b.power_plugged)


def gpu_temp() -> int | None:
    try:
        import pynvml as nv

        nv.nvmlInit()
        t = nv.nvmlDeviceGetTemperature(nv.nvmlDeviceGetHandleByIndex(0), nv.NVML_TEMPERATURE_GPU)
        nv.nvmlShutdown()
        return int(t)
    except Exception:  # noqa: BLE001
        return None


def resources() -> dict:
    import psutil

    return {
        "disk_free_gib": round(shutil.disk_usage(ROOT).free / 2**30, 2),
        "ram_available_gib": round(psutil.virtual_memory().available / 2**30, 2),
        "gpu_temp_c": gpu_temp(),
        "ac_power": ac_power(),
    }


def run_dir_for(config_path: str) -> tuple[Path | None, str | None]:
    import yaml

    name = yaml.safe_load((ROOT / config_path).read_text(encoding="utf-8"))["name"]
    from llmlab.quarantine import is_quarantined

    found = []
    for manifest in RUNS.glob("*/manifest.json"):
        if is_quarantined(manifest.parent):  # contaminated runs are never selected for resumption
            continue
        recorded = json.loads(manifest.read_text(encoding="utf-8"))
        # The run name is stored under config.name (see 2B deviation D1); older code read only the top level,
        # so no existing run was ever found and every launch created a fresh directory (2E incident, 2026-12-21).
        if (recorded.get("name") or recorded.get("config", {}).get("name")) == name:
            found.append(manifest.parent)
    if not found:
        return None, None
    latest = sorted(found)[-1]
    status_file = latest / "status.json"
    status = json.loads(status_file.read_text(encoding="utf-8")).get("status") if status_file.exists() else None
    return latest, status


def gate(phase: str, start_temp: int, idle_gap: float, last_end: float | None, ac_wait_min: float) -> bool:
    if last_end is not None and idle_gap > 0:
        remaining = idle_gap - (time.time() - last_end)
        if remaining > 0:
            log("idle_gap_wait", phase=phase, seconds=round(remaining))
            time.sleep(remaining)
    deadline = time.time() + ac_wait_min * 60
    while ac_power() is False:
        if time.time() > deadline:
            log("stop_no_ac", phase=phase, **resources())
            return False
        time.sleep(30)
    deadline = time.time() + 30 * 60
    while True:
        t = gpu_temp()
        if t is None or t <= start_temp:
            break
        if time.time() > deadline:
            log("stop_gpu_too_hot", phase=phase, gpu_temp_c=t)
            return False
        time.sleep(15)
    res = resources()
    if res["disk_free_gib"] < 10:
        log("stop_low_disk", phase=phase, **res)
        return False
    log("gate_passed", phase=phase, start_temp_limit_c=start_temp, **res)
    return True


def main() -> int:
    from llmlab.benchlock import BenchmarkLockError, acquire

    try:
        lock = acquire("sequence")
    except BenchmarkLockError as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 7
    try:
        return _main()
    finally:
        lock.release()


def _main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", default="2B,2B-profile,2C,2E")
    parser.add_argument("--ac-wait-min", type=float, default=20)
    args = parser.parse_args()
    phases = set(args.only.split(","))
    last_end: float | None = None
    log("sequence_start", phases=sorted(phases))
    for phase, kind, target, start_temp, gap in STEPS:
        if phase not in phases:
            continue
        if kind == "perf":
            existing, status = run_dir_for(target)
            if status in ("completed", "completed_with_missing"):
                log("skip_completed", phase=phase, run=existing.name, status=status)
                continue
            if not gate(phase, start_temp, gap, last_end, args.ac_wait_min):
                return 2
            cmd = ["uv", "run", "llmlab", "perf", "run", "--config", target]
            if existing is not None:
                cmd += ["--resume", str(existing)]
            for m in MANUAL:
                cmd += ["--manual", m]
        else:
            done = sorted(DIAG.glob(f"{target}_*/decode_profile.json"))
            if done and "finished_preflight" in json.loads(done[-1].read_text(encoding="utf-8")):
                log("skip_completed", phase=phase, run=done[-1].parent.name)
                continue
            if not gate(phase, start_temp, gap, last_end, args.ac_wait_min):
                return 2
            stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
            cmd = ["uv", "run", "python", "-m", "llmlab.diagnostics.decode_profile",
                   "--out", str(DIAG / f"{target}_{stamp}")]
        log("step_start", phase=phase, cmd=" ".join(cmd))
        t0 = time.time()
        proc = subprocess.run(cmd, cwd=ROOT)
        last_end = time.time()
        log("step_end", phase=phase, target=target, exit_code=proc.returncode,
            minutes=round((last_end - t0) / 60, 1), **resources())
        if proc.returncode not in (0, 4):  # 4 = completed with validation issues (recorded)
            log("sequence_stopped", phase=phase, exit_code=proc.returncode)
            return proc.returncode
    log("sequence_end")
    return 0


if __name__ == "__main__":
    sys.exit(main())
