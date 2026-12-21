"""Supplementary (unregistered, exploratory) analysis of the Phase 2E session interruption.

The registered analysis (``kv_cache.py``) is not touched and is reported separately. This module
compares trials taken before and after an interruption (AC loss, cold restart) *within matched cells*,
and lists comparison pairs whose cache-on and cache-off trials fall on opposite sides of it.

Usage::  uv run python -m llmlab.confirmatory.kv_cache_session_supp RUN_DIR OUT_DIR
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

from llmlab.confirmatory.kv_cache import _cell_key
from llmlab.quarantine import assert_usable

GAP_S = 600.0  # a pause of at least 10 minutes between consecutive records starts a new session
METRICS = ("e2e_ms", "ttft_ms", "tpot_ms", "gpu_energy_per_output_token_j", "gpu_power_mean_w",
           "gpu_graphics_clock_mean_mhz", "gpu_temp_mean_c", "pre_trial_gpu_temp_c")
RATIO_METRICS = ("e2e_ms", "ttft_ms", "tpot_ms", "gpu_energy_per_output_token_j", "gpu_power_mean_w",
                 "gpu_graphics_clock_mean_mhz")
SEED = 20261221


def _t(r: dict) -> float:
    return datetime.fromisoformat(r["recorded_at"]).timestamp()


def load_with_sessions(run_dir: Path) -> list[dict[str, Any]]:
    assert_usable(run_dir, "supplementary analysis")
    recs = []
    for line in (run_dir / "trials.jsonl").read_text(encoding="utf-8").splitlines():
        try:
            recs.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    session, prev = 0, None
    for r in recs:
        t = _t(r)
        if prev is not None and t - prev >= GAP_S:
            session += 1
        r["_session"], prev = session, t
    return recs


def _med(xs: list[float]) -> float:
    return float(np.median(xs))


def _boot_ci(logs: np.ndarray, n: int = 10000) -> tuple[float, float, float]:
    rng = np.random.default_rng(SEED)
    boots = logs[rng.integers(0, len(logs), (n, len(logs)))].mean(axis=1)
    return float(np.exp(logs.mean())), float(np.exp(np.quantile(boots, 0.025))), float(np.exp(np.quantile(boots, 0.975)))


def analyse(recs: list[dict[str, Any]]) -> dict[str, Any]:
    measured = [r for r in recs if r.get("record_type") == "measured" and r.get("status") == "success"]
    n_sessions = max((r["_session"] for r in recs), default=0) + 1
    out: dict[str, Any] = {"n_sessions": n_sessions, "gap_rule_s": GAP_S, "note":
                           "Exploratory and unregistered. The registered analysis is unchanged and reported separately."}
    spans = defaultdict(lambda: [1e18, 0.0, 0])
    for r in recs:
        s = spans[r["_session"]]
        s[0], s[1], s[2] = min(s[0], _t(r)), max(s[1], _t(r)), s[2] + 1
    out["sessions"] = {str(k): {"start": datetime.fromtimestamp(v[0]).astimezone().isoformat(), "records": v[2],
                                "measured": sum(1 for r in measured if r["_session"] == k)} for k, v in spans.items()}
    if n_sessions < 2:
        out["conclusion"] = "no interruption found in this run"
        return out
    # ---- split pairs (cache-on and cache-off of one cell/repetition on opposite sides of the interruption)
    slots: dict[tuple, dict[bool, dict]] = defaultdict(dict)
    for r in measured:
        slots[(*_cell_key(r), r["repetition"])][bool(r["condition"]["use_cache"])] = r
    split, whole = [], 0
    for key, sides in slots.items():
        if True in sides and False in sides:
            if sides[True]["_session"] != sides[False]["_session"]:
                split.append({"cell": list(key[:-1]), "repetition": key[-1],
                              "cache_on_session": sides[True]["_session"], "cache_off_session": sides[False]["_session"]})
            else:
                whole += 1
    out["pairs"] = {"complete_pairs": whole + len(split), "within_one_session": whole, "split_across_interruption": len(split),
                    "split_list": split}
    # ---- cells measured in both sessions: within-cell post/pre comparison
    cells: dict[tuple, dict[int, list[dict]]] = defaultdict(lambda: defaultdict(list))
    for r in measured:
        cells[(*_cell_key(r), bool(r["condition"]["use_cache"]))][r["_session"]].append(r)
    matched = {k: v for k, v in cells.items() if 0 in v and (n_sessions - 1) in v}
    out["matched_cells"] = {"n_cells_total": len(cells), "n_cells_in_both_sessions": len(matched)}
    effects = {}
    for m in RATIO_METRICS:
        logs = []
        for v in matched.values():
            pre = [r[m] for r in v[0] if r.get(m) is not None and r[m] > 0]
            post = [r[m] for r in v[n_sessions - 1] if r.get(m) is not None and r[m] > 0]
            if pre and post:
                logs.append(np.log(_med(post) / _med(pre)))
        if len(logs) >= 3:
            g, lo, hi = _boot_ci(np.array(logs))
            effects[m] = {"post_over_pre_geomean": g, "ci95_bootstrap_over_cells": [lo, hi], "n_cells": len(logs)}
    out["post_vs_pre_within_cell"] = effects
    # temperature, clocks, throttling by session (descriptive)
    desc = {}
    for s in range(n_sessions):
        rs = [r for r in measured if r["_session"] == s]
        if not rs:
            continue
        desc[str(s)] = {m: {"median": _med([r[m] for r in rs if r.get(m) is not None]),
                            "iqr": [float(np.quantile([r[m] for r in rs if r.get(m) is not None], q)) for q in (0.25, 0.75)]}
                        for m in METRICS if any(r.get(m) is not None for r in rs)}
        desc[str(s)]["n"] = len(rs)
        desc[str(s)]["throttle_masks"] = {str(k): sum(1 for r in rs if r.get("gpu_throttle_mask") == k)
                                          for k in sorted({r.get("gpu_throttle_mask") for r in rs}, key=str)}
    out["descriptive_by_session"] = desc
    # ---- cold-restart effect: first trials after the resume vs the same cells later in that session
    post = [r for r in measured if r["_session"] == n_sessions - 1]
    first_k = 6
    early, late = post[:first_k], post[first_k:]
    cold = {}
    if early and late:
        by_cell = defaultdict(list)
        for r in late:
            by_cell[(*_cell_key(r), bool(r["condition"]["use_cache"]))].append(r["e2e_ms"])
        logs = [np.log(r["e2e_ms"] / _med(by_cell[(*_cell_key(r), bool(r["condition"]["use_cache"]))]))
                for r in early if by_cell.get((*_cell_key(r), bool(r["condition"]["use_cache"])))]
        if len(logs) >= 3:
            g, lo, hi = _boot_ci(np.array(logs))
            cold["first_trials_after_restart_vs_same_cell_later"] = {"n": len(logs), "ratio": g, "ci95": [lo, hi],
                                                                      "first_k": first_k}
    cp = [(r["_session"], r.get("e2e_ms") or r.get("request_latency_ms"), r.get("ttft_ms"))
          for r in recs if r.get("record_type") == "cold_probe"]
    cold["cold_probes_(session,e2e_ms,ttft_ms)"] = cp
    out["cold_restart"] = cold
    return out


def report(res: dict[str, Any]) -> str:
    L = ["# Phase 2E session-interruption supplementary analysis (exploratory, unregistered)", "",
         res["note"], "", f"Sessions detected: {res['n_sessions']} (new session = pause of at least {int(res['gap_rule_s'])} s)", ""]
    for k, v in res["sessions"].items():
        L.append(f"* session {k}: start {v['start']}, {v['records']} records, {v['measured']} measured")
    if "pairs" in res:
        p = res["pairs"]
        L += ["", "## Comparison pairs", f"* complete pairs: {p['complete_pairs']}; within one session: {p['within_one_session']}; "
              f"**split across the interruption: {p['split_across_interruption']}**"]
        L += [f"  * {s['cell']} rep {s['repetition']} (on: session {s['cache_on_session']}, off: session {s['cache_off_session']})"
              for s in p["split_list"]]
        mc = res["matched_cells"]
        L += ["", f"## Matched cells ({mc['n_cells_in_both_sessions']} of {mc['n_cells_total']} cells have trials in both sessions)",
              "", "| metric | post/pre (geometric mean) | 95% CI (bootstrap over cells) | cells |", "|---|---|---|---|"]
        for m, e in res["post_vs_pre_within_cell"].items():
            L.append(f"| {m} | {e['post_over_pre_geomean']:.3f} | {e['ci95_bootstrap_over_cells'][0]:.3f} to "
                     f"{e['ci95_bootstrap_over_cells'][1]:.3f} | {e['n_cells']} |")
        L += ["", "## Temperature, clocks and throttling by session (median, IQR)"]
        for s, d in res["descriptive_by_session"].items():
            L.append(f"* session {s} (n={d['n']}): " + "; ".join(
                f"{m} {d[m]['median']:.1f} [{d[m]['iqr'][0]:.1f}, {d[m]['iqr'][1]:.1f}]"
                for m in ("pre_trial_gpu_temp_c", "gpu_temp_mean_c", "gpu_graphics_clock_mean_mhz", "gpu_power_mean_w") if m in d)
                + f"; throttle masks {d['throttle_masks']}")
        L += ["", "## Cold restart", "```", json.dumps(res["cold_restart"], indent=1, default=str), "```"]
    else:
        L.append(res.get("conclusion", ""))
    return "\n".join(L) + "\n"


def main(argv: list[str] | None = None) -> int:
    run_dir, out_dir = (Path(a) for a in (argv or sys.argv[1:])[:2])
    res = analyse(load_with_sessions(run_dir))
    res["run"] = run_dir.name
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "session_interruption.json").write_text(json.dumps(res, indent=2, default=str), encoding="utf-8")
    (out_dir / "session_interruption.md").write_text(report(res), encoding="utf-8")
    print(report(res))
    return 0


if __name__ == "__main__":
    sys.exit(main())
