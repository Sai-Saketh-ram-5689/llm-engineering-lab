"""Detached, resumable pipeline for the work that follows the Phase 2E timing sequence.

Stages (run in order; a stage already logged as done is skipped on relaunch):

  wait_2E    wait until the 2E sequence has ended (benchmark lock free, sequence_log says sequence_end)
  supp_2E    supplementary session-interruption analysis (exploratory, separate from the registered analysis)
  an_2C      registered Phase 2C analysis (capacity)
  an_2E      registered Phase 2E analysis (paired KV cache)
  collect_2DF  Phase 2D-F attention-backend timing study (GPU; takes the benchmark lock)
  analyse_2DF  Phase 2D-F analysis
  cal_2H, mon_2H, an_2H   Phase 2H host-scheduling diagnostic (GPU; the agent must stay idle during mon_2H)
  dl_*       Batch 1 model downloads, one at a time, free-space floor 10 GiB (no timing is running then)

GPU stages stop the pipeline on failure (observations are never deleted). Analysis stages log failures and continue.
Progress: results/runs/pipeline_log.jsonl. Usage:  uv run python scripts/run_post_2e_pipeline.py
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
RUNS = ROOT / "results" / "runs"
LOG = RUNS / "pipeline_log.jsonl"
SEQ_LOG = RUNS / "sequence_log.jsonl"
SUPP_OUT = ROOT / "results" / "confirmatory" / "phase2e_kv_cache" / "supplementary" / "session_interruption"
CFG = "configs/experiments/"


def log(event: str, **kw) -> None:
    rec = {"t": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "event": event, **kw}
    with LOG.open("a", encoding="utf-8") as h:
        h.write(json.dumps(rec) + "\n")


def done_stages() -> set[str]:
    if not LOG.exists():
        return set()
    return {json.loads(l)["stage"] for l in LOG.read_text(encoding="utf-8").splitlines() if '"stage_done"' in l}


def last_seq_event() -> str | None:
    lines = SEQ_LOG.read_text(encoding="utf-8").splitlines() if SEQ_LOG.exists() else []
    return json.loads(lines[-1])["event"] if lines else None


def py(*args: str) -> list[str]:
    return ["uv", "run", "python", *args]


def run(cmd: list[str]) -> tuple[int, str]:
    p = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    return p.returncode, (p.stdout or "") + (p.stderr or "")


def main() -> int:
    import run_confirmatory_sequence as seq
    from llmlab.benchlock import BenchmarkLockError, acquire

    done = done_stages()
    log("pipeline_start", already_done=sorted(done))

    def stage(name: str, fatal: bool, build, gpu: bool = False) -> bool:
        if name in done:
            return True
        if gpu and not seq.gate(name, 60, 300, None, 20):
            log("pipeline_stopped", stage=name, reason="gate failed (AC, temperature or disk); see sequence_log")
            return False
        cmd = build()
        log("stage_start", stage=name, cmd=" ".join(cmd)[:300])
        t0 = time.time()
        code, out = run(cmd)
        log("stage_end" if code == 0 else "stage_failed", stage=name, exit_code=code, minutes=round((time.time() - t0) / 60, 1),
            tail=out.strip().splitlines()[-3:] if out.strip() else [])
        if code == 0:
            log("stage_done", stage=name, last_line=out.strip().splitlines()[-1][:300] if out.strip() else "")
            done.add(name)
            return True
        return not fatal

    # ---- wait for the 2E sequence (any owner of the benchmark lock) to finish
    if "wait_2E" not in done:
        while True:
            try:
                acquire("pipeline-probe", allow_inherited=False).release()
                break
            except BenchmarkLockError:
                time.sleep(60)
        ev = last_seq_event()
        if ev != "sequence_end":
            log("pipeline_stopped", stage="wait_2E", reason=f"sequence did not end cleanly (last event: {ev}); resume 2E first")
            return 3
        log("stage_done", stage="wait_2E")
        done.add("wait_2E")

    d05, _ = seq.run_dir_for(CFG + "kv_cache_2e_05b_fp16.yaml")
    d15, _ = seq.run_dir_for(CFG + "kv_cache_2e_15b_nf4.yaml")
    d2c, _ = seq.run_dir_for(CFG + "oversub_context_2c.yaml")

    stage("supp_2E", False, lambda: py("-m", "llmlab.confirmatory.kv_cache_session_supp", str(d05), str(SUPP_OUT / "05b_fp16")))
    stage("supp_2E_15b", False, lambda: py("-m", "llmlab.confirmatory.kv_cache_session_supp", str(d15), str(SUPP_OUT / "15b_nf4")))
    stage("an_2C", False, lambda: py("-m", "llmlab.confirmatory.capacity", str(d2c)))
    stage("an_2E", False, lambda: py("-m", "llmlab.confirmatory.kv_cache", str(d05), str(d15)))

    stamp = {}

    def collect_cmd() -> list[str]:
        return py("-m", "llmlab.confirmatory.attention_backends", "collect")

    if not stage("collect_2DF", True, collect_cmd, gpu=True):
        return 4
    # the collect command prints the output directory as its last line
    collected = [l for l in LOG.read_text(encoding="utf-8").splitlines() if '"stage": "collect_2DF"' in l and '"stage_done"' in l]
    out_dir = json.loads(collected[-1])["last_line"] if collected else ""
    stage("analyse_2DF", False, lambda: py("-m", "llmlab.confirmatory.attention_backends", "analyse", out_dir))

    h = "llmlab.diagnostics.host_scheduling"
    if not stage("cal_2H", True, lambda: py("-m", h, "calibrate"), gpu=True):
        return 5
    if not stage("mon_2H", True, lambda: py("-m", h, "monitor"), gpu=True):
        return 6
    mon_dirs = sorted(p.parent for p in (ROOT / "results" / "diagnostics").glob("*/monitor.jsonl") if "host_sched" in str(p))
    if mon_dirs:
        stage("an_2H", False, lambda: py("-m", h, "analyse", str(mon_dirs[-1])))

    for key in ("qwen3-0.6b", "smollm2-360m-instruct", "qwen3-1.7b"):
        if not stage(f"dl_{key}", True, lambda k=key: ["uv", "run", "llmlab", "models", "download", k, "--yes", "--min-free-gib", "10"]):
            return 7
    log("pipeline_end")
    return 0


if __name__ == "__main__":
    sys.exit(main())
