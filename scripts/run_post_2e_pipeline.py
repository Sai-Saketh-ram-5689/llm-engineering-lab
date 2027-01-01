"""Detached, resumable pipeline for the work after the Phase 2E timing sequence (v2, 2026-12-22).

Stages, in order. Each is verified by its OUTPUTS (see ``llmlab.pipeline_engine``): a verified stage is skipped on relaunch, a stage
whose process exits 0 but whose outputs are missing is a failure, and every fatal stop writes ``pipeline_stopped``.

  wait_2E        requires completed 2E and 2C runs (otherwise stops: finish them first)
  supp_2E*       supplementary session-interruption analysis (exploratory; non-fatal)
  an_2C, an_2E   registered analyses (non-fatal)
  collect_2DF    2D-F timing study through ``guarded_collect`` (GPU; fatal)       analyse_2DF  (non-fatal)
  cal_2H, mon_2H, an_2H   Phase 2H diagnostic (GPU; the agent must stay idle during mon_2H)
  dl_*, smoke_*  Batch 1 downloads one at a time (10 GiB floor, no timing running), each followed by an inference smoke test

Progress: results/runs/pipeline_log.jsonl (append-only). Full output of every stage: logs/pipeline_stages/<launch>_<stage>.log.
Only one pipeline can run (named lock ``pipeline``); GPU stages take the benchmark lock themselves.

Usage:  uv run python scripts/run_post_2e_pipeline.py [--only collect_2DF,analyse_2DF,...]
Exit codes: 0 complete or complete with warnings, 9 complete with unresolved failures, 3 stopped, 7 another pipeline is running.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))
RUNS = ROOT / "results" / "runs"
LOG = RUNS / "pipeline_log.jsonl"
STAGE_LOGS = ROOT / "logs" / "pipeline_stages"
SUPP_OUT = ROOT / "results" / "confirmatory" / "phase2e_kv_cache" / "supplementary" / "session_interruption"
D2F = ROOT / "results" / "confirmatory" / "phase2d_backends"
H2 = ROOT / "results" / "diagnostics" / "phase2h_host_scheduling"
CFG = "configs/experiments/"
BATCH1 = ("qwen3-0.6b", "smollm2-360m-instruct", "qwen3-1.7b")


def py(*args: str) -> list[str]:
    return ["uv", "run", "python", *args]


def jload(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def exists_json(path: Path, check=lambda d: True) -> tuple[bool, str]:
    try:
        if check(jload(path)):
            return True, str(path)
        return False, f"{path} fails its content check"
    except (OSError, ValueError, KeyError, TypeError) as error:
        return False, f"{path}: {type(error).__name__}"


def main(argv: list[str] | None = None) -> int:
    import run_confirmatory_sequence as seq
    from llmlab.benchlock import BenchmarkLockError, acquire
    from llmlab.confirmatory.guarded_collect import classify_run
    from llmlab.pipeline_engine import Engine, Stage, subprocess_runner

    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="")
    args = ap.parse_args(argv)

    try:
        plock = acquire("pipeline", name="pipeline")
    except BenchmarkLockError as error:
        LOG.parent.mkdir(parents=True, exist_ok=True)
        with LOG.open("a", encoding="utf-8") as h:
            h.write(json.dumps({"t": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "event": "pipeline_launch_blocked",
                                "reason": str(error)[:300]}) + "\n")
        print(f"ERROR: {error}", file=sys.stderr)
        return 7
    try:
        d05, s05 = seq.run_dir_for(CFG + "kv_cache_2e_05b_fp16.yaml")
        d15, s15 = seq.run_dir_for(CFG + "kv_cache_2e_15b_nf4.yaml")
        d2c, s2c = seq.run_dir_for(CFG + "oversub_context_2c.yaml")

        def wait_verify():
            for label, d, s in (("2E 0.5B", d05, s05), ("2E 1.5B", d15, s15), ("2C", d2c, s2c)):
                if s not in ("completed", "completed_with_missing"):
                    return False, f"{label} run is not completed (status {s})"
            return True, "2E and 2C runs completed"

        def d2f_complete():
            runs = [d for d in sorted(D2F.glob("*")) if d.is_dir() and classify_run(d)["status"] == "complete"]
            return runs[-1] if runs else None

        def collect_verify():
            d = d2f_complete()
            return (True, str(d)) if d else (False, "no complete 2D-F timing run found")

        def analyse2f_verify():
            d = d2f_complete()
            if d is None:
                return False, "no complete 2D-F run"
            ok1, w1 = exists_json(d / "derived" / "attention_backends.json")
            return (ok1 and (d / "derived" / "report.md").exists()), w1

        def h2_dirs(name):
            return sorted(p.parent for p in H2.glob(f"*/{name}")) if H2.exists() else []

        def mon_complete():
            """A monitoring session counts only if the whole registered design is present (see monitor_completeness)."""
            from llmlab.diagnostics.host_scheduling import monitor_completeness

            interrupted = set()
            reg = H2 / "interrupted_sessions.json"
            if reg.exists():
                interrupted = set(jload(reg).get("interrupted", {}))
            for d in h2_dirs("monitor.jsonl"):
                if d.name not in interrupted and monitor_completeness(d / "monitor.jsonl")["complete"]:
                    return d
            return None

        def dl_verify(key):
            def check():
                try:
                    from llmlab.registry import get_model, local_snapshot

                    p = local_snapshot(get_model(key))
                    return (p is not None), f"{key}: {p}"
                except Exception as error:  # noqa: BLE001
                    return False, f"{key}: {type(error).__name__}: {error}"[:200]
            return check

        last_gpu_end = [None]

        def gate(name: str) -> bool:
            ok = seq.gate(name, 60, 300, last_gpu_end[0], 20)
            last_gpu_end[0] = time.time()
            return ok

        kvmod = "llmlab.confirmatory.kv_cache_session_supp"
        stages = [
            Stage("wait_2E", lambda: py("-c", "import time; time.sleep(60)"), wait_verify, fatal=True),
            Stage("supp_2E", lambda: py("-m", kvmod, str(d05), str(SUPP_OUT / "05b_fp16")),
                  lambda: exists_json(SUPP_OUT / "05b_fp16" / "session_interruption.json"), needs=("wait_2E",)),
            Stage("supp_2E_15b", lambda: py("-m", kvmod, str(d15), str(SUPP_OUT / "15b_nf4")),
                  lambda: exists_json(SUPP_OUT / "15b_nf4" / "session_interruption.json"), needs=("wait_2E",)),
            Stage("an_2C", lambda: py("-m", "llmlab.confirmatory.capacity", str(d2c)),
                  lambda: exists_json(d2c / "derived" / "capacity_2c.json",
                                      lambda c: all(isinstance(p.get("practical"), bool) for g in c["groups"].values() for p in g["per_length"])),
                  needs=("wait_2E",)),
            Stage("an_2E", lambda: py("-m", "llmlab.confirmatory.kv_cache", str(d05), str(d15)),
                  lambda: exists_json(d05 / "derived" / "kv_cache_2e.json", lambda c: bool(c.get("cells") or c)), needs=("wait_2E",)),
            Stage("collect_2DF", lambda: py("-m", "llmlab.confirmatory.guarded_collect"), collect_verify, fatal=True, gpu=True,
                  needs=("wait_2E",)),
            Stage("analyse_2DF", lambda: py("-m", "llmlab.confirmatory.attention_backends", "analyse", str(d2f_complete())),
                  analyse2f_verify, needs=("collect_2DF",)),
            Stage("cal_2H", lambda: py("-m", "llmlab.diagnostics.host_scheduling", "calibrate"),
                  lambda: (bool(h2_dirs("calibration.json")), "calibration present"), fatal=True, gpu=True, needs=("collect_2DF",)),
            Stage("mon_2H", lambda: py("-m", "llmlab.diagnostics.host_scheduling", "monitor"),
                  lambda: ((mon_complete() is not None), str(mon_complete())), fatal=True, gpu=True, needs=("cal_2H",)),
            Stage("an_2H", lambda: py("-m", "llmlab.diagnostics.host_scheduling", "analyse", str(mon_complete())),
                  lambda: ((mon_complete() is not None and (mon_complete() / "analysis.json").exists()), "analysis.json"), needs=("mon_2H",)),
        ]
        def smoke_verify(key):
            return lambda: exists_json(ROOT / "results" / "model_smoke" / f"{key}.json", lambda d: d.get("ok") is True)

        for key in BATCH1:
            stages.append(Stage(f"dl_{key}", lambda k=key: ["uv", "run", "llmlab", "models", "download", k, "--yes", "--min-free-gib", "10"],
                                dl_verify(key), fatal=True))
            stages.append(Stage(f"smoke_{key}", lambda k=key: py("scripts/smoke_model.py", k), smoke_verify(key), gpu=True,
                                needs=(f"dl_{key}",)))
        if args.only:
            wanted = set(args.only.split(","))
            stages = [s for s in stages if s.name in wanted or s.name == "wait_2E"]
        engine = Engine(LOG, STAGE_LOGS, subprocess_runner(ROOT), gate=gate)
        result = engine.run(stages)
        print(json.dumps({k: v for k, v in result.items() if k != "verified"}))
        return {"complete": 0, "complete_with_warnings": 0, "complete_with_unresolved_failures": 9}.get(result["status"], 3)
    finally:
        plock.release()


if __name__ == "__main__":
    sys.exit(main())
