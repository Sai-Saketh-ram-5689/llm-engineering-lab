"""Phase 2H: host-side scheduling and GPU inference (observational diagnostic).

Pre-registered in ``docs/protocols/phase2h_host_scheduling.md``. It is run only after the registered
experiments. Nothing here sets CPU affinity, process priority, power plans or any operating-system
setting. The only manipulated factors are the lab's own instrumentation level and a light
companion process started by this study (section 3 of the protocol).

Commands::

    uv run python -m llmlab.diagnostics.host_scheduling calibrate
    uv run python -m llmlab.diagnostics.host_scheduling monitor
    uv run python -m llmlab.diagnostics.host_scheduling analyse RUN_DIR
    uv run python -m llmlab.diagnostics.host_scheduling supplementary-2b
"""

from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import random
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from llmlab.paths import RESULTS_DIR, RUNS_DIR

OUT_ROOT = RESULTS_DIR / "diagnostics" / "phase2h_host_scheduling"
SEED = 2026121961
N_BOOT = 10000

# Calibration (protocol section 2)
CAL_PHASES = (1, 2, 4, 8, 12)        # concurrent busy worker processes
CAL_PHASE_S = 20.0
CAL_WINDOW_S = 0.02
CAL_MIN_WINDOWS_PER_CLASS = 30
CAL_STABLE_FRACTION = 0.80
CAL_MIN_RATIO = 1.15

# Monitoring (protocol section 3)
MODEL_KEY = "qwen2.5-0.5b-instruct"
PROMPT_TOKENS, NEW_TOKENS = 128, 64
BLOCK_S = 240.0
CONDITIONS = (("minimal", "off"), ("full", "off"), ("minimal", "on"), ("full", "on"))
N_BLOCK_ROUNDS = 4                    # 4 rounds x 4 conditions x 4 min = 64 min
PROFILE_EVERY = 10                    # every 10th trial in 'full' blocks is profiled (analysed separately)
SAMPLER_INTERVAL_S = 0.2
PROC_SAMPLE_S = 5.0
COMPANION_PERIOD_S, COMPANION_BUSY_S = 2.0, 0.05

# Analysis (protocol section 4)
SLOW_FACTOR = 1.5
HAC_LAG = 10
OVERHEAD_LIMIT = 0.02


# ------------------------------------------------------------------ calibration
def _busy_worker(seconds: float, window: float, q) -> None:
    from llmlab.hostcpu import current_processor

    rows, end = [], time.perf_counter() + seconds
    while time.perf_counter() < end:
        before, n, t0 = current_processor(), 0, time.perf_counter()
        while time.perf_counter() - t0 < window:
            for _ in range(200):
                n += 1
        dt = time.perf_counter() - t0
        rows.append((before, current_processor(), n / dt))
    q.put(rows)


def calibrate(out: Path) -> dict[str, Any]:
    """Observational: workers are placed by the scheduler; no affinity is set."""
    from llmlab.hostcpu import describe
    from llmlab.winpdh_cpu import PdhCpu

    info = describe()
    pdh = PdhCpu()
    pdh.read()
    phases = []
    for k in CAL_PHASES:
        q = mp.get_context("spawn").Queue()
        procs = [mp.get_context("spawn").Process(target=_busy_worker, args=(CAL_PHASE_S, CAL_WINDOW_S, q))
                 for _ in range(k)]
        for p in procs:
            p.start()
        time.sleep(CAL_PHASE_S / 2)
        cpu_mid = pdh.read()
        rows = [r for _ in procs for r in q.get(timeout=CAL_PHASE_S * 4)]
        for p in procs:
            p.join()
        phases.append({"workers": k, "windows": rows, "pdh_mid": cpu_mid})
        time.sleep(3)
    pdh.close()
    result = {"host_cpu": info, "pdh_available": pdh.error is None, "pdh_error": pdh.error,
              "phases": phases, "evaluation": evaluate_calibration(phases, info.get("efficiency_classes"))}
    out.mkdir(parents=True, exist_ok=True)
    (out / "calibration.json").write_text(json.dumps(result, indent=1, default=str), encoding="utf-8")
    return result


def _median_ci(x: Sequence[float], seed: int = SEED) -> tuple[float, float, float]:
    a = np.asarray(x, float)
    rng = np.random.default_rng(seed)
    meds = np.median(a[rng.integers(0, len(a), (2000, len(a)))], axis=1)
    return float(np.median(a)), float(np.quantile(meds, 0.025)), float(np.quantile(meds, 0.975))


def evaluate_calibration(phases: list[dict], classes: list[int] | None) -> dict[str, Any]:
    """Protocol section 2 criteria: heterogeneity, placement stability, discrimination."""
    if not classes:
        return {"heterogeneous": None, "reliable": False, "reason": "efficiency classes unavailable"}
    heterogeneous = len(set(classes)) > 1
    top = max(classes)
    per_phase, any_discriminates = [], False
    all_rows = [r for ph in phases for r in ph["windows"]]
    stable = [r for r in all_rows if r[0] is not None and r[0] == r[1]]
    stable_fraction = len(stable) / len(all_rows) if all_rows else 0.0
    for ph in phases:
        rows = [r for r in ph["windows"] if r[0] is not None and r[0] == r[1] and r[0] < len(classes)]
        p = [r[2] for r in rows if classes[r[0]] == top]
        e = [r[2] for r in rows if classes[r[0]] != top]
        entry = {"workers": ph["workers"], "n_p": len(p), "n_e": len(e)}
        if len(p) >= CAL_MIN_WINDOWS_PER_CLASS and len(e) >= CAL_MIN_WINDOWS_PER_CLASS:
            mp_, plo, phi = _median_ci(p)
            me, elo, ehi = _median_ci(e)
            entry.update(p_rate=mp_, p_ci=[plo, phi], e_rate=me, e_ci=[elo, ehi], ratio=mp_ / me,
                         separated=plo > ehi)
            any_discriminates |= bool(entry["separated"] and mp_ / me >= CAL_MIN_RATIO)
        per_phase.append(entry)
    reliable = heterogeneous and stable_fraction >= CAL_STABLE_FRACTION and any_discriminates
    return {"heterogeneous": heterogeneous, "stable_fraction": stable_fraction, "per_phase": per_phase,
            "discriminates": any_discriminates, "reliable": reliable,
            "rule": f"heterogeneous AND stable fraction >= {CAL_STABLE_FRACTION} AND some phase with >= "
                    f"{CAL_MIN_WINDOWS_PER_CLASS} windows per class whose P/E median-rate 95% CIs separate with "
                    f"ratio >= {CAL_MIN_RATIO}"}


# ------------------------------------------------------------------ monitoring
_COMPANION = r"""
import time, sys
period, busy, end = float(sys.argv[1]), float(sys.argv[2]), time.time() + float(sys.argv[3])
while time.time() < end:
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < busy:
        pass
    time.sleep(max(0.0, period - busy))
"""


class _HostSampler(threading.Thread):
    """Background sampler for 'full' blocks: PDH per-core counters, user idle, foreground, top processes."""

    def __init__(self, write) -> None:
        super().__init__(daemon=True)
        from llmlab.winpdh_cpu import PdhCpu

        self.write, self.stop_event, self.pdh = write, threading.Event(), PdhCpu()
        self.latest: dict[str, Any] = {}

    def run(self) -> None:
        import psutil

        from llmlab.winpdh_cpu import foreground_process, user_idle_seconds

        last_proc = 0.0
        me = psutil.Process()
        self.pdh.read()
        while not self.stop_event.wait(SAMPLER_INTERVAL_S):
            rec: dict[str, Any] = {"type": "host_sample", "mono": time.perf_counter(), "cpu": self.pdh.read(),
                                   "user_idle_s": user_idle_seconds(), "foreground": foreground_process()}
            if time.perf_counter() - last_proc >= PROC_SAMPLE_S:
                last_proc = time.perf_counter()
                procs = []
                for p in psutil.process_iter(["pid", "name", "cpu_percent"]):
                    if p.info["pid"] != me.pid and (p.info["cpu_percent"] or 0) > 0:
                        procs.append((p.info["cpu_percent"], p.info["name"]))
                rec["top_processes"] = sorted(procs, reverse=True)[:8]
            self.latest = rec
            self.write(rec)

    def stop(self) -> None:
        self.stop_event.set()
        self.join(timeout=5)
        self.pdh.close()


def _step_hook(stamps: list):
    """LogitsProcessor recording (perf_counter, processor) at every decode step; returns scores unchanged."""
    from llmlab.hostcpu import current_processor

    def hook(input_ids, scores):
        stamps.append((time.perf_counter(), current_processor()))
        return scores
    return hook


def _trial(model, tok, batch, instrumentation: str, profile: bool) -> dict[str, Any]:
    import torch
    from transformers import LogitsProcessorList

    from llmlab.hostcpu import current_processor

    stamps: list = []
    kw: dict[str, Any] = dict(max_new_tokens=NEW_TOKENS, min_new_tokens=NEW_TOKENS, do_sample=False,
                              pad_token_id=tok.pad_token_id or tok.eos_token_id)
    if instrumentation == "full":
        kw["logits_processor"] = LogitsProcessorList([_step_hook(stamps)])
    rec: dict[str, Any] = {"cpu_start": current_processor()}
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    if profile:
        from torch.profiler import ProfilerActivity, profile as prof

        with prof(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as p:
            with torch.inference_mode():
                model.generate(**batch, **kw)
            torch.cuda.synchronize()
        rec["profile"] = summarize_profile(p)
    else:
        with torch.inference_mode():
            model.generate(**batch, **kw)
        torch.cuda.synchronize()
    t1 = time.perf_counter()
    rec.update(cpu_end=current_processor(), e2e_ms=(t1 - t0) * 1000, t_start=t0, t_end=t1)
    if stamps:
        ts = [s[0] for s in stamps]
        rec["ttft_ms"] = (ts[0] - t0) * 1000
        rec["tpot_ms"] = (ts[-1] - ts[0]) / (len(ts) - 1) * 1000 if len(ts) > 1 else None
        rec["step_cpus"] = [s[1] for s in stamps]
        rec["step_ms"] = [round((b - a) * 1000, 3) for a, b in zip(ts, ts[1:])]
    else:
        rec["tpot_ms"] = None  # minimal blocks: per-trial e2e only
    return rec


def summarize_profile(p) -> dict[str, Any]:
    """GPU busy/idle intervals, launch intervals and synchronization time from one profiled trial."""
    kernels, launches, sync_us = [], [], 0.0
    for e in p.events():
        dev = str(getattr(e, "device_type", ""))
        tr = e.time_range
        if "CUDA" in dev:
            kernels.append((tr.start, tr.end))
        elif e.name in ("cudaLaunchKernel", "cuLaunchKernel", "cudaLaunchKernelExC"):
            launches.append(tr.start)
        elif "Synchronize" in e.name:
            sync_us += tr.end - tr.start
    kernels.sort()
    launches.sort()
    if not kernels:
        return {"n_kernels": 0}
    span = kernels[-1][1] - kernels[0][0]
    busy, cur_s, cur_e = 0.0, kernels[0][0], kernels[0][1]
    gaps = []
    for s, e in kernels[1:]:
        if s > cur_e:
            busy += cur_e - cur_s
            gaps.append(s - cur_e)
            cur_s, cur_e = s, e
        else:
            cur_e = max(cur_e, e)
    busy += cur_e - cur_s
    li = np.diff(launches) if len(launches) > 1 else np.array([])
    return {"n_kernels": len(kernels), "n_launches": len(launches), "gpu_span_ms": span / 1000,
            "gpu_busy_fraction": busy / span if span else None,
            "gpu_idle_gap_us": {"median": float(np.median(gaps)) if gaps else None,
                                "p90": float(np.quantile(gaps, 0.9)) if gaps else None, "n": len(gaps)},
            "launch_interval_us": {"median": float(np.median(li)) if li.size else None,
                                   "p90": float(np.quantile(li, 0.9)) if li.size else None},
            "sync_ms": sync_us / 1000}


def monitor(out: Path) -> Path:
    import torch

    from llmlab.env import _power_plugged
    from llmlab.hostcpu import describe
    from llmlab.loader import LoadConfig, load_model, unload
    from llmlab.preflight import capture
    from llmlab.provenance import code_state
    from llmlab.registry import get_model
    from llmlab.telemetry import TelemetrySampler
    from llmlab.workloads import synthetic_batch

    out.mkdir(parents=True, exist_ok=True)
    path = out / "monitor.jsonl"
    lock = threading.Lock()

    def write(rec: dict[str, Any]) -> None:
        with lock, path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps({"seq_wall": time.time(), **rec}, default=str) + "\n")

    order = [c for _ in range(N_BLOCK_ROUNDS) for c in random.Random(SEED + _).sample(CONDITIONS, len(CONDITIONS))]
    write({"type": "session_start", "plan": order, "host_cpu": describe(), "preflight": capture(),
           "code_state": code_state(out / "uncommitted.diff"), "protocol": "docs/protocols/phase2h_host_scheduling.md"})
    loaded = load_model(get_model(MODEL_KEY), LoadConfig(precision="fp16", attn_implementation="sdpa"))
    batch = synthetic_batch(loaded.tokenizer, PROMPT_TOKENS, 1, "cuda:0")
    for _ in range(3):  # warm-up, recorded
        write({"type": "warmup", **_trial(loaded.model, loaded.tokenizer, batch, "minimal", False)})
    trial_index = 0
    temp_probe = TelemetrySampler(interval_s=1.0, windows_counters=False)  # not started: on-demand NVML reads
    try:
        for block, (instr, companion) in enumerate(order):
            if _power_plugged() is False:
                write({"type": "ac_power_lost", "block": block})
                break
            comp = None
            if companion == "on":
                comp = subprocess.Popen([sys.executable, "-I", "-c", _COMPANION, str(COMPANION_PERIOD_S),
                                         str(COMPANION_BUSY_S), str(BLOCK_S + 10)])
            sampler = _HostSampler(write) if instr == "full" else None
            gpu = TelemetrySampler(interval_s=SAMPLER_INTERVAL_S, windows_counters=False) if instr == "full" else None
            if sampler:
                sampler.start()
                gpu.start()
            write({"type": "block_start", "block": block, "instrumentation": instr, "companion": companion})
            end, k = time.perf_counter() + BLOCK_S, 0
            while time.perf_counter() < end:
                temp = temp_probe.gpu_temperature()  # same cost in every condition
                if temp is not None and temp > 80:
                    t_wait = time.perf_counter()
                    while temp is not None and temp > 70 and time.perf_counter() - t_wait < 600:
                        time.sleep(5)
                        temp = temp_probe.gpu_temperature()
                    write({"type": "cooldown", "block": block, "waited_s": time.perf_counter() - t_wait, "temp_c": temp})
                    end += time.perf_counter() - t_wait  # the block keeps its measuring time
                profile = instr == "full" and k % PROFILE_EVERY == PROFILE_EVERY - 1
                rec = _trial(loaded.model, loaded.tokenizer, batch, instr, profile)
                if gpu:
                    rec["gpu"] = gpu.window_stats(rec["t_start"], rec["t_end"])
                if sampler:
                    rec["host_at_end"] = {k2: sampler.latest.get(k2) for k2 in ("user_idle_s", "foreground")}
                write({"type": "trial", "trial_index": trial_index, "block": block, "k_in_block": k,
                       "instrumentation": instr, "companion": companion, "profiled": profile, **rec})
                trial_index += 1
                k += 1
            if sampler:
                sampler.stop()
                gpu.stop()
            if comp:
                comp.terminate()
            write({"type": "block_end", "block": block, "n_trials": k})
    finally:
        unload(loaded)
        torch.cuda.empty_cache()
        write({"type": "session_end"})
    return out


# ------------------------------------------------------------------ analysis helpers (pure)
def runs_test(flags: Sequence[bool]) -> dict[str, Any]:
    """Wald-Wolfowitz runs test on a time-ordered binary sequence (clustering if z < 0)."""
    x = [bool(f) for f in flags]
    n1, n2 = sum(x), len(x) - sum(x)
    if n1 == 0 or n2 == 0:
        return {"runs": 1 if x else 0, "z": None, "p_two_sided": None, "n_slow": n1, "n_normal": n2}
    runs = 1 + sum(a != b for a, b in zip(x, x[1:]))
    n = n1 + n2
    mu = 2 * n1 * n2 / n + 1
    var = 2 * n1 * n2 * (2 * n1 * n2 - n) / (n * n * (n - 1))
    z = (runs - mu) / math.sqrt(var) if var > 0 else None
    p = math.erfc(abs(z) / math.sqrt(2)) if z is not None else None
    return {"runs": runs, "expected_runs": mu, "z": z, "p_two_sided": p, "n_slow": n1, "n_normal": n2}


def episodes(flags: Sequence[bool]) -> list[int]:
    """Lengths of consecutive runs of True."""
    out, cur = [], 0
    for f in flags:
        if f:
            cur += 1
        elif cur:
            out.append(cur)
            cur = 0
    if cur:
        out.append(cur)
    return out


def transition_matrix(flags: Sequence[bool]) -> dict[str, float | None]:
    pairs = list(zip(flags, flags[1:]))

    def p(a, b):
        den = sum(1 for x, _ in pairs if x == a)
        return sum(1 for x, y in pairs if x == a and y == b) / den if den else None
    return {"p_slow_given_slow": p(True, True), "p_slow_given_normal": p(False, True)}


def newey_west_ols(y: np.ndarray, X: np.ndarray, lag: int = HAC_LAG) -> dict[str, np.ndarray]:
    """OLS with Newey-West (Bartlett) HAC standard errors for time-ordered observations."""
    X = np.column_stack([np.ones(len(y)), X])
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    u = y - X @ beta
    xu = X * u[:, None]
    S = xu.T @ xu
    for L in range(1, min(lag, len(y) - 1) + 1):
        w = 1 - L / (lag + 1)
        G = xu[L:].T @ xu[:-L]
        S += w * (G + G.T)
    XtX_inv = np.linalg.pinv(X.T @ X)
    cov = XtX_inv @ S @ XtX_inv
    return {"beta": beta, "se": np.sqrt(np.clip(np.diag(cov), 0, None))}


def block_bootstrap_diff(values: Sequence[float], groups: Sequence[bool], blocks: Sequence[int],
                         n_boot: int = N_BOOT, seed: int = SEED) -> dict[str, Any]:
    """Difference of means (group True − False), resampling whole blocks (cluster bootstrap)."""
    v, g, b = np.asarray(values, float), np.asarray(groups, bool), np.asarray(blocks)
    ids = np.unique(b)
    point = float(v[g].mean() - v[~g].mean()) if g.any() and (~g).any() else None
    if point is None:
        return {"diff": None}
    rng = np.random.default_rng(seed)
    idx = {i: np.flatnonzero(b == i) for i in ids}
    diffs = []
    for _ in range(n_boot):
        take = np.concatenate([idx[i] for i in rng.choice(ids, len(ids))])
        gg, vv = g[take], v[take]
        if gg.any() and (~gg).any():
            diffs.append(vv[gg].mean() - vv[~gg].mean())
    lo, hi = (np.quantile(diffs, [0.025, 0.975]) if diffs else (None, None))
    return {"diff": point, "ci95": [float(lo), float(hi)] if diffs else None, "n_boot_valid": len(diffs)}


def classify_slow(values: Sequence[float], cells: Sequence[Any]) -> list[bool]:
    """Supplementary label only: value > SLOW_FACTOR x the cell's 20th percentile. Never an exclusion."""
    by: dict[Any, list[float]] = {}
    for v, c in zip(values, cells):
        by.setdefault(c, []).append(v)
    ref = {c: float(np.quantile(v, 0.2)) for c, v in by.items()}
    return [v > SLOW_FACTOR * ref[c] for v, c in zip(values, cells)]


# ------------------------------------------------------------------ analyses
def analyse(run_dir: Path) -> dict[str, Any]:
    recs = [json.loads(x) for x in (run_dir / "monitor.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
    cal = json.loads((run_dir / "calibration.json").read_text(encoding="utf-8")) if (run_dir / "calibration.json").exists() else None
    classes = (cal or {}).get("host_cpu", {}).get("efficiency_classes")
    reliable = bool(cal and cal["evaluation"]["reliable"])
    trials = sorted((r for r in recs if r["type"] == "trial"), key=lambda r: r["trial_index"])
    main = [r for r in trials if not r["profiled"]]
    # Per-token time comparable across instrumentation levels: e2e / tokens (TPOT needs step hooks).
    for r in main:
        r["ms_per_token_e2e"] = r["e2e_ms"] / NEW_TOKENS
    y = np.log([r["ms_per_token_e2e"] for r in main])
    slow = classify_slow([r["ms_per_token_e2e"] for r in main], [r["instrumentation"] for r in main])
    blocks = [r["block"] for r in main]
    res: dict[str, Any] = {"n_trials": len(trials), "n_profiled": sum(r["profiled"] for r in trials),
                           "calibration_reliable": reliable,
                           "clustering": {"runs_test": runs_test(slow), "episode_lengths": episodes(slow),
                                          "transitions": transition_matrix(slow), "n_slow": sum(slow)}}
    # Instrumentation overhead (minimal vs full), block bootstrap on log per-token time.
    full = [r["instrumentation"] == "full" for r in main]
    d = block_bootstrap_diff(y, full, blocks)
    res["instrumentation_overhead"] = {**d, "ratio": math.exp(d["diff"]) if d.get("diff") is not None else None,
                                       "limit": OVERHEAD_LIMIT,
                                       "within_limit": (d.get("ci95") is not None and math.exp(d["ci95"][1]) - 1 < OVERHEAD_LIMIT)}
    comp = [r["companion"] == "on" for r in main]
    dc = block_bootstrap_diff(y, comp, blocks)
    res["companion_effect"] = {**dc, "ratio": math.exp(dc["diff"]) if dc.get("diff") is not None else None}
    # Placement and host covariates (full blocks only: step-level CPU numbers exist there).
    fb = [r for r in main if r["instrumentation"] == "full" and r.get("step_cpus")]
    if fb and classes:
        top = max(classes)
        e_frac = [np.mean([c is not None and c < len(classes) and classes[c] != top for c in r["step_cpus"]]) for r in fb]
        migr = [sum(a != b for a, b in zip(r["step_cpus"], r["step_cpus"][1:])) / max(1, len(r["step_cpus"]) - 1) for r in fb]
        idle = [float(((r.get("host_at_end") or {}).get("user_idle_s") or 0) > 60) for r in fb]
        clock = [((r.get("gpu") or {}).get("gpu_graphics_clock_mean_mhz") or np.nan) for r in fb]
        X = np.column_stack([e_frac, migr, idle, [float(r["companion"] == "on") for r in fb]])
        yy = np.log([r["tpot_ms"] for r in fb])
        nw = newey_west_ols(yy, X)
        names = ["intercept", "e_core_step_fraction", "migrations_per_step", "user_idle_gt_60s", "companion_on"]
        res["association_log_tpot"] = {
            "n": len(fb), "placement_measure_reliable": reliable,
            "coefficients": {n: {"beta": float(b), "se_hac": float(s), "pct_effect": float(math.expm1(b)) * 100,
                                 "ci95_pct": [float(math.expm1(b - 1.96 * s)) * 100, float(math.expm1(b + 1.96 * s)) * 100]}
                             for n, b, s in zip(names, nw["beta"], nw["se"])},
            "descriptive": {"mean_e_core_fraction": float(np.mean(e_frac)), "mean_migrations_per_step": float(np.mean(migr)),
                            "share_user_idle": float(np.mean(idle)), "gpu_clock_median": float(np.nanmedian(clock))}}
        slow_fb = classify_slow([r["tpot_ms"] for r in fb], ["full"] * len(fb))
        res["slow_vs_condition_full_blocks"] = {
            name: block_bootstrap_diff(vals, slow_fb, [r["block"] for r in fb])
            for name, vals in (("e_core_step_fraction", e_frac), ("migrations_per_step", migr), ("user_idle_gt_60s", idle))}
    prof = [r for r in trials if r["profiled"] and r.get("profile", {}).get("n_kernels")]
    if prof:
        pslow = classify_slow([r["e2e_ms"] for r in prof], ["p"] * len(prof))
        res["profiled"] = {"n": len(prof), "n_slow": sum(pslow), "rows": [
            {"trial_index": r["trial_index"], "slow": s, "e2e_ms": r["e2e_ms"], **r["profile"]} for r, s in zip(prof, pslow)]}
    return res


def supplementary_2b(out: Path) -> dict[str, Any]:
    """Supplementary to the registered Phase 2B analysis: temporal clustering of slow trials.

    The registered analysis is unchanged and keeps every trial. This adds runs tests and episode
    lengths per session, and a time-ordered moving-block bootstrap of the H-B ratios as a sensitivity
    check against serial dependence.
    """
    from llmlab.confirmatory.batch_scaling import B_HIGH, B_LOW, CONFIGS, HYPOTHESES

    runs = sorted(RUNS_DIR.glob("*_confirm_batch_scaling_s*"))
    result: dict[str, Any] = {"label": "supplementary, not part of the registered decision rules", "sessions": {}}
    pooled: dict[tuple, list] = {}
    per_run: dict[str, list] = {}
    for run in runs:
        recs = [json.loads(x) for x in (run / "trials.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
        m = sorted((r for r in recs if r["record_type"] == "measured" and r["status"] == "success"),
                   key=lambda r: r["start_perf"])
        per_run[run.name] = m
        flags = classify_slow([r["tpot_ms"] for r in m],
                              [(r["model"], r["load_config"], r["condition"]["batch_size"]) for r in m])
        result["sessions"][run.name] = {"n": len(m), "n_slow": sum(flags), "runs_test": runs_test(flags),
                                        "episode_lengths": episodes(flags), "transitions": transition_matrix(flags)}
        for r in m:
            pooled.setdefault((r["model"], r["load_config"]), []).append((run.name, r))
    # Deviation D1 (2H protocol): the slow label with cells pooled over sessions, as in protocol section 1.
    # The within-session label above stays; a session that is slow throughout hides from its own P20.
    flat = [(name, r) for name, m in per_run.items() for r in m]
    pooled_flags = classify_slow([r["tpot_ms"] for _, r in flat],
                                 [(r["model"], r["load_config"], r["condition"]["batch_size"]) for _, r in flat])
    result["label_cells"] = {"sessions": "P20 within each session (as first implemented)",
                             "sessions_pooled_cells": "P20 over all sessions per (model, config, batch); deviation D1"}
    result["sessions_pooled_cells"] = {}
    i = 0
    for name, m in per_run.items():
        f = pooled_flags[i:i + len(m)]
        i += len(m)
        result["sessions_pooled_cells"][name] = {"n": len(m), "n_slow": sum(f), "runs_test": runs_test(f),
                                                 "episode_lengths": episodes(f), "transitions": transition_matrix(f)}
    rng = np.random.default_rng(SEED)
    sens = []
    for h in HYPOTHESES:
        for model, cfg in CONFIGS:
            rows = pooled.get((model, cfg), [])
            if not rows:
                continue
            # Moving blocks of 10 consecutive trials within each session (time order kept).
            by_s: dict[str, list] = {}
            for s, r in rows:
                by_s.setdefault(s, []).append(r)
            blocks = [seq[i:i + 10] for seq in by_s.values() for i in range(0, len(seq), 10)]

            def ratio(bl):
                hi = [r[h.metric] for b in bl for r in b if r["condition"]["batch_size"] == B_HIGH and r.get(h.metric)]
                lo = [r[h.metric] for b in bl for r in b if r["condition"]["batch_size"] == B_LOW and r.get(h.metric)]
                return (np.mean(hi) / np.mean(lo)) if hi and lo else np.nan
            point = ratio(blocks)
            boots = [ratio([blocks[i] for i in rng.integers(0, len(blocks), len(blocks))]) for _ in range(2000)]
            boots = [b for b in boots if np.isfinite(b)]
            a = 0.05 / len(HYPOTHESES) / len(CONFIGS)  # registered Bonferroni level (deviation D1 addition)
            sens.append({"hypothesis": h.hid, "model": model, "load_config": cfg, "ratio": float(point),
                         "ci95_block_bootstrap": [float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))],
                         "ci_bonferroni_block_bootstrap": [float(np.quantile(boots, a / 2)),
                                                           float(np.quantile(boots, 1 - a / 2))],
                         "bonferroni_level": 1 - a, "threshold": h.threshold, "direction": h.direction,
                         "n_blocks": len(blocks)})
    result["block_bootstrap_ratios"] = sens
    out.mkdir(parents=True, exist_ok=True)
    (out / "clustering_2b.json").write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")
    return result


def monitor_completeness(path: Path) -> dict[str, Any]:
    """Judge a ``monitor.jsonl`` against the registered design. ``session_end`` alone is NOT completion:
    the monitor writes it in a ``finally`` block, also after an AC-power stop or an exception.

    Complete means: one session_start; all registered blocks (N_BLOCK_ROUNDS x len(CONDITIONS)) started and ended in order with
    the planned (instrumentation, companion) condition; each block_end n_trials equals its trial records and is positive;
    consecutive trial indices; exactly 3 recorded warm-ups; no ac_power_lost record; session_end is the last record.
    """
    problems: list[str] = []
    recs: list[dict[str, Any]] = []
    bad = 0
    if path.exists():
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
            if line.strip():
                try:
                    recs.append(json.loads(line))
                except json.JSONDecodeError:
                    bad += 1
    if bad:
        problems.append(f"{bad} unparsable line(s)")
    starts = [r for r in recs if r.get("type") == "session_start"]
    if len(starts) != 1:
        problems.append(f"{len(starts)} session_start records (need 1)")
    plan = [tuple(c) for c in starts[0].get("plan", [])] if starts else []
    expected = N_BLOCK_ROUNDS * len(CONDITIONS)
    if len(plan) != expected:
        problems.append(f"plan has {len(plan)} blocks (need {expected})")
    bstarts = [r for r in recs if r.get("type") == "block_start"]
    bends = [r for r in recs if r.get("type") == "block_end"]
    if [r["block"] for r in bstarts] != list(range(expected)):
        problems.append(f"block_start indices {[r['block'] for r in bstarts]} != 0..{expected - 1}")
    if [r["block"] for r in bends] != list(range(expected)):
        problems.append(f"block_end count {len(bends)} of {expected}")
    for r in bstarts:
        if r["block"] < len(plan) and (r.get("instrumentation"), r.get("companion")) != plan[r["block"]]:
            problems.append(f"block {r['block']} condition differs from plan")
    trials = [r for r in recs if r.get("type") == "trial"]
    per_block = {b: sum(1 for t in trials if t.get("block") == b) for b in range(expected)}
    for r in bends:
        if r.get("n_trials") != per_block.get(r["block"]) or not r.get("n_trials"):
            problems.append(f"block {r['block']} n_trials {r.get('n_trials')} vs {per_block.get(r['block'])} trial records")
    if [t.get("trial_index") for t in trials] != list(range(len(trials))):
        problems.append("trial indices are not consecutive from 0")
    if sum(1 for r in recs if r.get("type") == "warmup") != 3:
        problems.append("warm-up records != 3")
    if any(r.get("type") == "ac_power_lost" for r in recs):
        problems.append("ac_power_lost recorded")
    if not recs or recs[-1].get("type") != "session_end":
        problems.append("no terminal session_end record")
    return {"complete": not problems, "problems": problems, "blocks_ended": len(bends), "blocks_expected": expected,
            "trials": len(trials), "has_session_end": bool(recs and recs[-1].get("type") == "session_end")}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Phase 2H host scheduling diagnostic")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("calibrate", "monitor"):
        p = sub.add_parser(name)
        p.add_argument("--out", type=Path)
    a = sub.add_parser("analyse")
    a.add_argument("run_dir", type=Path)
    sub.add_parser("supplementary-2b")
    args = ap.parse_args(argv)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    if args.cmd in ("calibrate", "monitor"):
        out = args.out
        if out is None and args.cmd == "monitor":  # default: the latest calibration without a monitor run
            cands = [d for d in sorted(OUT_ROOT.glob("*")) if (d / "calibration.json").exists()
                     and not (d / "monitor.jsonl").exists()]
            if not cands:
                ap.error("run 'calibrate' first (the monitor run is analysed together with its calibration)")
            out = cands[-1]
        out = out or OUT_ROOT / stamp
        from llmlab.benchlock import benchmark_lock

        with benchmark_lock(f"host_scheduling {args.cmd}"):
            result = calibrate(out) if args.cmd == "calibrate" else monitor(out)
        print(json.dumps(result["evaluation"], indent=2) if args.cmd == "calibrate" else str(result))
        return 0
    if args.cmd == "analyse":
        status = monitor_completeness(args.run_dir / "monitor.jsonl")
        if not status["complete"]:
            print("refusing to analyse: monitoring session is incomplete (registered analysis needs the full design): "
                  + "; ".join(status["problems"][:6]), file=sys.stderr)
            return 2
        res = analyse(args.run_dir)
        (args.run_dir / "analysis.json").write_text(json.dumps(res, indent=2, default=str), encoding="utf-8")
        print(json.dumps({k: v for k, v in res.items() if k != "profiled"}, indent=2, default=str)[:6000])
        return 0
    res = supplementary_2b(RESULTS_DIR / "confirmatory" / "phase2b_batch_scaling" / "supplementary")
    print(json.dumps(res, indent=2, default=str)[:6000])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
