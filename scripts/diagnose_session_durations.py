"""Diagnostic (exploratory): why do Phase 2B sessions differ in elapsed time?

This is not part of the registered Phase 2B analysis and changes none of its inputs,
exclusions or decisions. It reads the raw session records and reports:

* A wall-clock budget per session, split into:
  * process start to first load;
  * model loading;
  * warm-up and cold-probe calls;
  * measured inference (sum of e2e);
  * gaps between consecutive calls (cool-down waits, telemetry, cleanup);
  * group transitions.
* Matched (model, load config, batch size) cells: mean e2e, TPOT, decode throughput, GPU
  temperature (pre-trial, mean, max), graphics clock, power, throttle-reason frequencies,
  CPU utilization and system RAM in use, with ratios to session 1.
* Every cool-down field the runner recorded.

Usage::

    uv run python scripts/diagnose_session_durations.py [--out results/confirmatory/phase2b_batch_scaling/diagnostics]
"""

from __future__ import annotations

import argparse
import json
import statistics
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "results" / "runs"


def _ts(s: str) -> float:
    return datetime.fromisoformat(s).timestamp()


def _mean(xs):
    xs = [x for x in xs if x is not None]
    return statistics.fmean(xs) if xs else None


def _find(obj, key):
    """First value of ``key`` anywhere in a nested record."""
    if isinstance(obj, dict):
        if key in obj:
            return obj[key]
        for v in obj.values():
            hit = _find(v, key)
            if hit is not None:
                return hit
    return None


def load(run: Path) -> list[dict]:
    return [json.loads(x) for x in (run / "trials.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]


def budget(run: Path, recs: list[dict]) -> dict:
    status = json.loads((run / "status.json").read_text(encoding="utf-8")) if (run / "status.json").exists() else {}
    manifest = json.loads((run / "manifest.json").read_text(encoding="utf-8"))
    t_start = _ts(manifest["created_at"])
    t_end = max(_ts(r["recorded_at"]) for r in recs if "recorded_at" in r)
    calls = sorted((r for r in recs if "start_perf" in r and "end_perf" in r), key=lambda r: r["start_perf"])
    by_type = defaultdict(float)
    for r in calls:
        by_type[r["record_type"]] += r["end_perf"] - r["start_perf"]
    gaps_within, gaps_between = [], []
    for a, b in zip(calls, calls[1:]):
        gap = b["start_perf"] - a["end_perf"]
        (gaps_within if a.get("group_key") == b.get("group_key") else gaps_between).append(gap)
    loads = [r for r in recs if r["record_type"] == "load"]
    load_s = sum(float(_find(r, "load_time_s") or 0) for r in loads)
    cool = [{"record_type": r["record_type"], "cooldown_s": r["cooldown_s"],
             "reached": r.get("cooldown_reached_target"), "temp_after_c": r.get("pre_trial_gpu_temp_c")}
            for r in recs if "cooldown_s" in r]
    cool_wait = sum(float(c["cooldown_s"]) for c in cool)
    first_call = calls[0]["start_perf"] if calls else None
    t0_perf = first_call - (_ts(calls[0].get("recorded_at", manifest["created_at"])) - t_start) if calls else None
    return {
        "run": run.name, "elapsed_s": t_end - t_start, "status": status.get("status"),
        "n_calls_timed": len(calls), "call_seconds_by_type": dict(by_type),
        "measured_inference_s": by_type.get("measured", 0.0),
        "warmup_and_probe_s": by_type.get("warmup", 0.0) + by_type.get("cold_probe", 0.0),
        "gaps_within_group_s": sum(gaps_within), "gap_within_median_s": statistics.median(gaps_within) if gaps_within else None,
        "gap_within_max_s": max(gaps_within) if gaps_within else None,
        "n_gaps_over_10s": sum(g > 10 for g in gaps_within),
        "gaps_between_groups_s": sum(gaps_between), "load_seconds_recorded": load_s, "n_loads": len(loads),
        "cooldown_records": len(cool), "cooldown_wait_s_recorded": cool_wait, "cooldowns": cool,
        "unaccounted_s": (t_end - t_start) - sum(by_type.values()) - sum(gaps_within) - sum(gaps_between),
        "_t0_perf": t0_perf,
    }


def cells(recs: list[dict]) -> dict:
    out = {}
    groups = defaultdict(list)
    for r in recs:
        if r["record_type"] == "measured" and r.get("status") == "success":
            groups[(r["model"], r["load_config"], r["condition"]["batch_size"])].append(r)
    for key, rs in groups.items():
        reasons = Counter(x for r in rs for x in (r.get("gpu_throttle_reasons") or []))
        out["|".join(map(str, key))] = {
            "n": len(rs), "e2e_ms": _mean(r["e2e_ms"] for r in rs), "tpot_ms": _mean(r["tpot_ms"] for r in rs),
            "decode_tok_s": _mean(r["decode_tokens_per_s"] for r in rs),
            "pre_trial_temp_c": _mean(r.get("pre_trial_gpu_temp_c") for r in rs),
            "temp_mean_c": _mean(r.get("gpu_temp_mean_c") for r in rs), "temp_max_c": max(r.get("gpu_temp_max_c") or 0 for r in rs),
            "clock_mean_mhz": _mean(r.get("gpu_graphics_clock_mean_mhz") for r in rs),
            "clock_min_mhz": min((r.get("gpu_graphics_clock_min_mhz") or 1e9) for r in rs),
            "power_mean_w": _mean(r.get("gpu_power_mean_w") for r in rs),
            "cpu_util_pct": _mean(r.get("cpu_util_mean_pct") for r in rs),
            "ram_used_max_mib": max(r.get("system_ram_used_max_mib") or 0 for r in rs),
            "throttle_reason_fraction": {k: v / len(rs) for k, v in sorted(reasons.items())},
        }
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "confirmatory" / "phase2b_batch_scaling" / "diagnostics")
    args = ap.parse_args(argv)
    runs = sorted(RUNS.glob("*_confirm_batch_scaling_s*"))
    data = {r.name: load(r) for r in runs}
    budgets = [budget(r, data[r.name]) for r in runs]
    cell = {r.name: cells(data[r.name]) for r in runs}
    base = runs[0].name
    comparisons = {}
    for key in sorted(cell[base]):
        row = {"session_1": cell[base][key]}
        for r in runs[1:]:
            c = cell[r.name].get(key)
            if c:
                row[r.name] = c
                row[r.name + "__ratio_to_s1"] = {m: (c[m] / cell[base][key][m]) if cell[base][key].get(m) else None
                                                for m in ("e2e_ms", "tpot_ms", "decode_tok_s", "clock_mean_mhz", "power_mean_w",
                                                          "cpu_util_pct")}
        comparisons[key] = row
    result = {"label": "exploratory diagnostic; not part of the registered Phase 2B analysis",
              "budgets": [{k: v for k, v in b.items() if not k.startswith("_")} for b in budgets],
              "matched_cells": comparisons}
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "session_durations.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    lines = ["# Phase 2B session elapsed-time diagnostic (exploratory)", "",
             "Not part of the registered analysis; no inputs, exclusions or decisions were changed.", "",
             "| session | elapsed s | measured inference s | warm-up+probe s | gaps within groups s | n gaps >10 s | between groups s | loads s | cool-down wait s | unaccounted s |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for b in budgets:
        lines.append(f"| {b['run']} | {b['elapsed_s']:.0f} | {b['measured_inference_s']:.0f} | {b['warmup_and_probe_s']:.0f} | "
                     f"{b['gaps_within_group_s']:.0f} | {b['n_gaps_over_10s']} | {b['gaps_between_groups_s']:.0f} | "
                     f"{b['load_seconds_recorded']:.0f} | {b['cooldown_wait_s_recorded']:.0f} | {b['unaccounted_s']:.0f} |")
    lines += ["", "## Matched cells (mean over successful measured trials)", "",
              "| cell | session | n | e2e ms | TPOT ms | pre-trial °C | mean °C | clock MHz | power W | CPU % | throttle reasons |",
              "|---|---|---|---|---|---|---|---|---|---|---|"]
    for key, row in comparisons.items():
        for name, c in row.items():
            if name.endswith("__ratio_to_s1"):
                continue
            tr = ", ".join(f"{k} {v:.0%}" for k, v in c["throttle_reason_fraction"].items())
            lines.append(f"| {key} | {name[:8] if name != 'session_1' else 's1'} | {c['n']} | {c['e2e_ms']:.0f} | {c['tpot_ms']:.1f} | "
                         f"{c['pre_trial_temp_c']:.0f} | {c['temp_mean_c']:.0f} | {c['clock_mean_mhz']:.0f} | {c['power_mean_w']:.1f} | "
                         f"{c['cpu_util_pct']:.0f} | {tr} |")
    (args.out / "session_durations.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines[:4 + len(budgets) + 2]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
