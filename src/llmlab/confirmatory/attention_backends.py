"""Phase 2D-F: attention backend timing, memory, profiling and attribution.

Pre-registered in ``docs/protocols/phase2d_attention_backends.md``. Constants
below are part of that registration; changing them after data collection is a
protocol deviation and must be recorded in section 8 of the protocol.

Commands::

    uv run python -m llmlab.confirmatory.attention_backends collect [--resume DIR]
    uv run python -m llmlab.confirmatory.attention_backends analyse DIR
"""

from __future__ import annotations

import argparse
import contextlib
import json
import random
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterator

import numpy as np

from llmlab.confirmatory.batch_scaling import stratified_ratio_bootstrap
from llmlab.paths import RESULTS_DIR

# ------------------------------------------------------------------ registered constants
MODEL_KEY = "qwen2.5-0.5b-instruct"
CONFIRMATORY_ARMS = ("eager", "sdpa_default", "sdpa_math", "sdpa_cudnn")
EXPLORATORY_ARMS = ("sdpa_math_reduced",)
ARMS = CONFIRMATORY_ARMS + EXPLORATORY_ARMS
CORE_LENGTHS = (512, 1024, 2048, 3072, 4096)
EXTENDED_LENGTHS = (6144, 8192, 12288, 16384)  # sdpa_cudnn only, exploratory, gated
ATTRIBUTION_LENGTHS = (2048, 4096)
ROUNDS_PER_BLOCK = 5
WARMUP_CALLS = 3
SEED_DESIGN = 2026121941
BOOT_SEED = 2026121944
N_BOOT = 20000
N_TESTS = 6
ALPHA_B = 0.05 / N_TESTS
CI_TWO_SIDED = 1 - ALPHA_B
CI_EQUIVALENCE = 1 - 2 * ALPHA_B
H_D1_MAX_RATIO = 0.15
H_D3_SUPPORT_LOWER = 1.5
H_D3_REPLICATED_UPPER = 1.2
H_D4_MEMORY_TOL = 0.02
SPILL_MIB = 64.0
START_TEMP_C, PAUSE_TEMP_C, RESUME_TEMP_C, MAX_COOLDOWN_S = 60, 80, 70, 600
EXT_SAFETY_FACTOR, EXT_MARGIN_MIB = 1.5, 256.0
TELEMETRY_INTERVAL_S = 0.1
OUT_ROOT = RESULTS_DIR / "confirmatory" / "phase2d_backends"
MIB = 2**20

# Effective plan. ``--smoke`` replaces it with a tiny plan whose output is not confirmatory.
PLAN: dict[str, Any] = {"core": CORE_LENGTHS, "extended": EXTENDED_LENGTHS, "attribution": ATTRIBUTION_LENGTHS,
                        "rounds": ROUNDS_PER_BLOCK, "warmup": WARMUP_CALLS, "allow_battery": False, "smoke": False}
SMOKE_PLAN = {"core": (512, 1024), "extended": (6144,), "attribution": (1024,), "rounds": 1, "warmup": 1,
              "smoke": True}

# Qwen2.5-0.5B shapes, used only to label allocation sizes.
SHAPES = {"hq": 14, "hkv": 2, "d": 64, "hidden": 896, "inter": 4864}


@dataclass(frozen=True)
class Arm:
    name: str
    attn_implementation: str
    backend: str | None  # None = eager; "default" = no context
    reduced_math: bool = False


ARM_SPECS = {
    "eager": Arm("eager", "eager", None),
    "sdpa_default": Arm("sdpa_default", "sdpa", "default"),
    "sdpa_math": Arm("sdpa_math", "sdpa", "math"),
    "sdpa_cudnn": Arm("sdpa_cudnn", "sdpa", "cudnn"),
    "sdpa_math_reduced": Arm("sdpa_math_reduced", "sdpa", "math", reduced_math=True),
}


def arms_for(impl: str) -> list[str]:
    return [a for a in ARMS if ARM_SPECS[a].attn_implementation == impl]


def block_plan(seed: int = SEED_DESIGN) -> list[str]:
    """ABBA order of attention implementations, chosen by the registered seed."""
    first = random.Random(seed).choice(["eager", "sdpa"])
    second = "sdpa" if first == "eager" else "eager"
    return [first, second, second, first]


@contextlib.contextmanager
def arm_context(arm: str) -> Iterator[None]:
    """Strict backend selection (no fallback) plus the reduced-precision math flag."""
    import torch

    spec = ARM_SPECS[arm]
    previous = torch.backends.cuda.fp16_bf16_reduction_math_sdp_allowed()
    torch.backends.cuda.allow_fp16_bf16_reduction_math_sdp(spec.reduced_math)
    try:
        if spec.backend in (None, "default"):
            yield
        else:
            from torch.nn.attention import SDPBackend, sdpa_kernel

            backend = {"math": SDPBackend.MATH, "cudnn": SDPBackend.CUDNN_ATTENTION}[spec.backend]
            with sdpa_kernel([backend]):
                yield
    finally:
        torch.backends.cuda.allow_fp16_bf16_reduction_math_sdp(previous)


# ------------------------------------------------------------------ allocation labels (pure)
def size_candidates(L: int, s: dict[str, int] = SHAPES) -> dict[str, int]:
    hq, hkv, d, h, i = s["hq"], s["hkv"], s["d"], s["hidden"], s["inter"]
    return {
        "scores [hq,L,L] fp32": hq * L * L * 4,
        "scores [hq,L,L] fp16": hq * L * L * 2,
        "mask/bias [L,L] fp32": L * L * 4,
        "mask/bias [L,L] fp16": L * L * 2,
        "mask [L,L] bool": L * L,
        "q/out [hq,L,d] fp32": hq * L * d * 4,
        "q/out [hq,L,d] fp16": hq * L * d * 2,
        "k/v [hkv,L,d] fp32": hkv * L * d * 4,
        "k/v [hkv,L,d] fp16": hkv * L * d * 2,
        "hidden [L,h] fp32": L * h * 4,
        "hidden [L,h] fp16": L * h * 2,
        "mlp [L,inter] fp16": L * i * 2,
        "mlp [L,inter] fp32": L * i * 4,
    }


def label_size(size: int, L: int) -> str | None:
    """Name of the candidate tensor whose byte size matches ``size`` (allocator rounding tolerated)."""
    best = None
    for name, nbytes in size_candidates(L).items():
        tol = max(0.01 * nbytes, 4096)
        if abs(size - nbytes) <= tol and (best is None or abs(size - nbytes) < best[1]):
            best = (name, abs(size - nbytes))
    return best[0] if best else None


def replay_peak(events: list[dict[str, Any]]) -> dict[str, Any]:
    """Replay allocator trace events; return the live set at the peak of tracked bytes."""
    live: dict[int, dict[str, Any]] = {}
    total = peak = 0
    at_peak: list[dict[str, Any]] = []
    for e in events:
        action = e.get("action")
        if action == "alloc":
            live[e["addr"]] = e
            total += e["size"]
            if total > peak:
                peak = total
                at_peak = list(live.values())
        elif action in ("free_requested", "free_completed"):
            block = live.pop(e["addr"], None)
            if block is not None:
                total -= block["size"]
    return {"peak_bytes": peak, "live_at_peak": at_peak}


def _frame_label(frames: list[dict[str, Any]] | None) -> str:
    for fr in frames or []:
        name, fn = fr.get("name", ""), str(fr.get("filename", ""))
        if "transformers" in fn or "llmlab" in fn:
            return f"{Path(fn).name}:{fr.get('line')}:{name}"
    if frames:
        fr = frames[0]
        return f"{Path(str(fr.get('filename', ''))).name}:{fr.get('line')}:{fr.get('name', '')}"
    return "unknown"


def attribute(events: list[dict[str, Any]], L: int) -> dict[str, Any]:
    rep = replay_peak(events)
    groups: dict[tuple[str, str], dict[str, Any]] = {}
    for block in rep["live_at_peak"]:
        label = label_size(block["size"], L) or "unlabelled"
        key = (label, _frame_label(block.get("frames")))
        g = groups.setdefault(key, {"label": label, "frame": key[1], "count": 0, "bytes": 0, "sizes": set()})
        g["count"] += 1
        g["bytes"] += block["size"]
        g["sizes"].add(block["size"])
    rows = sorted(groups.values(), key=lambda g: -g["bytes"])
    for g in rows:
        g["mib"] = g.pop("bytes") / MIB
        g["sizes"] = sorted(g["sizes"])[:5]
    peak = rep["peak_bytes"]
    named = sum(g["mib"] for g in rows if g["label"] != "unlabelled") * MIB
    return {"peak_tracked_mib": peak / MIB, "named_fraction": (named / peak) if peak else None,
            "explained": bool(peak and named / peak >= 0.90), "groups": rows[:40]}


# ------------------------------------------------------------------ kernel categories (pure)
def kernel_category(name: str) -> str:
    n = name.lower()
    if ("cudnn" in n and ("sdpa" in n or "flash" in n)) or "fmha" in n or "flash_fwd" in n:
        return "attention_fused"
    if "softmax" in n:
        return "softmax"
    if any(s in n for s in ("gemm", "cutlass", "xmma", "gemv", "cublas", "sm80_", "ampere_")):
        return "gemm"
    return "elementwise_other"


# ------------------------------------------------------------------ measurement helpers
class _Writer:
    def __init__(self, path: Path) -> None:
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)

    def __call__(self, record: dict[str, Any]) -> None:
        record = {"t": datetime.now(timezone.utc).isoformat(timespec="milliseconds"), **record}
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, default=str) + "\n")
            fh.flush()


def _ac_power() -> bool | None:
    from llmlab.env import _power_plugged

    return _power_plugged()


def _timed(fn: Callable[[], Any]) -> dict[str, Any]:
    """CUDA-event ms, wall ms and host-CPU placement (read-only probe) for one call."""
    import torch

    from llmlab.hostcpu import CallProbe

    torch.cuda.synchronize()
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    with CallProbe() as probe:
        w0 = time.perf_counter()
        start.record()
        out = fn()
        end.record()
        torch.cuda.synchronize()
        wall = (time.perf_counter() - w0) * 1000
    del out
    return {"cuda_ms": float(start.elapsed_time(end)), "wall_ms": wall, "host": probe.result}


def _shared_now(sampler) -> float | None:
    counters = sampler.gpu_memory_counters() if sampler.windows_counters_available else None
    return None if not counters else counters.get("proc_shared_mib")


def _window(sampler, t0: float, t1: float, baseline_shared: float | None) -> dict[str, Any]:
    w = sampler.window_stats(t0, t1)
    shared = [x for x in (w.get("win_proc_shared_max_mib"), _shared_now(sampler)) if x is not None]
    spill = None
    if baseline_shared is not None and shared:
        spill = max(shared) - baseline_shared > SPILL_MIB
    return {"spilled": spill, "shared_max_mib": max(shared) if shared else None,
            "gpu_temp_max_c": w.get("gpu_temp_max_c"), "gpu_clock_mean_mhz": w.get("gpu_graphics_clock_mean_mhz"),
            "gpu_clock_min_mhz": w.get("gpu_graphics_clock_min_mhz"), "gpu_power_mean_w": w.get("gpu_power_mean_w"),
            "throttle_reasons": w.get("gpu_throttle_reasons"), "telemetry_samples": w.get("telemetry_samples")}


def _cooldown(sampler, write, where: dict[str, Any], start: bool = False) -> None:
    limit = START_TEMP_C if start else PAUSE_TEMP_C
    temp = sampler.gpu_temperature()
    if temp is None or temp <= limit:
        return
    t0 = time.monotonic()
    target = START_TEMP_C if start else RESUME_TEMP_C
    while temp is not None and temp > target and time.monotonic() - t0 < MAX_COOLDOWN_S:
        time.sleep(5)
        temp = sampler.gpu_temperature()
    write({"type": "cooldown", **where, "start_temp_c": limit, "end_temp_c": temp,
           "waited_s": round(time.monotonic() - t0, 1), "reached_target": temp is not None and temp <= target})


class ACPowerLost(RuntimeError):
    pass


def _require_ac(write, where: dict[str, Any]) -> None:
    if _ac_power() is False:
        if PLAN["allow_battery"]:
            write({"type": "battery_override", **where})
            return
        write({"type": "ac_power_lost", **where})
        raise ACPowerLost(str(where))


# ------------------------------------------------------------------ collection
def _forward(model, batch):
    import torch

    def call():
        with torch.inference_mode():
            return model(**batch, use_cache=True, logits_to_keep=1)
    return call


def _measure_memory(call: Callable[[], Any], arm: str) -> dict[str, Any]:
    import torch

    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    with arm_context(arm):
        out = call()
    torch.cuda.synchronize()
    rec = {"peak_extra_mib": (torch.cuda.max_memory_allocated() - base) / MIB,
           "peak_reserved_mib": torch.cuda.max_memory_reserved() / MIB}
    del out
    return rec


def _guarded(fn: Callable[[], dict[str, Any]]) -> dict[str, Any]:
    from llmlab.memory import cuda_cleanup, is_oom_error

    try:
        return {"status": "ok", **fn()}
    except ACPowerLost:
        raise
    except Exception as error:  # noqa: BLE001 - recorded, never dropped
        cuda_cleanup()
        return {"status": "oom" if is_oom_error(error) else "error", "error": str(error)[:500]}


def run_block(block: int, impl: str, write, sampler, attempt: int) -> None:
    import torch

    from llmlab.loader import LoadConfig, load_model, unload
    from llmlab.memory import cuda_cleanup
    from llmlab.registry import get_model
    from llmlab.workloads import synthetic_batch

    where = {"block": block, "impl": impl, "attempt": attempt}
    _require_ac(write, where)
    _cooldown(sampler, write, where, start=True)
    spec = get_model(MODEL_KEY)
    loaded = load_model(spec, LoadConfig(precision="fp16", attn_implementation=impl))
    model, tok = loaded.model, loaded.tokenizer
    rng = random.Random(SEED_DESIGN * 100 + block)
    arms = arms_for(impl)
    try:
        free, total = torch.cuda.mem_get_info()
        baseline_shared = _shared_now(sampler)
        write({"type": "block_start", **where, "arms": arms, "free_after_load_mib": free / MIB,
               "total_mib": total / MIB, "baseline_shared_mib": baseline_shared,
               "gpu_temp_c": sampler.gpu_temperature(), "ac_power": _ac_power(),
               "load_metadata": loaded.metadata})
        lengths = list(PLAN["core"])
        rng.shuffle(lengths)
        for L in lengths:
            batch = synthetic_batch(tok, L, 1, "cuda:0")
            call = _forward(model, batch)
            for arm in arms:  # cold call, warm-ups and an untimed memory call per arm
                def cold(arm=arm):
                    with arm_context(arm):
                        return _timed(call)
                t0 = time.perf_counter()
                rec = _guarded(cold)
                write({"type": "cold", **where, "arm": arm, "L": L, **rec,
                       **_window(sampler, t0, time.perf_counter(), baseline_shared)})
                for _ in range(PLAN["warmup"]):
                    _guarded(cold)
                t0 = time.perf_counter()
                rec = _guarded(lambda arm=arm: _measure_memory(call, arm))
                write({"type": "memory", **where, "arm": arm, "L": L, **rec,
                       **_window(sampler, t0, time.perf_counter(), baseline_shared)})
            for rnd in range(PLAN["rounds"]):
                _require_ac(write, {**where, "L": L, "round": rnd})
                _cooldown(sampler, write, {**where, "L": L, "round": rnd})
                order = arms[:]
                rng.shuffle(order)
                for arm in order:
                    def timed(arm=arm):
                        with arm_context(arm):
                            return _timed(call)
                    t0 = time.perf_counter()
                    rec = _guarded(timed)
                    write({"type": "timed", **where, "arm": arm, "L": L, "round": rnd, "order": order.index(arm),
                           **rec, **_window(sampler, t0, time.perf_counter(), baseline_shared)})
            del batch, call
            cuda_cleanup()
        if impl == "sdpa":
            _extended(block, where, model, tok, write, sampler, baseline_shared, free)
        write({"type": "block_end", **where, "gpu_temp_c": sampler.gpu_temperature()})
    finally:
        unload(loaded)
        cuda_cleanup()


def _extended(block, where, model, tok, write, sampler, baseline_shared, free_bytes) -> None:
    """Exploratory cuDNN ladder beyond 4096 tokens, under the registered memory gate."""
    from llmlab.memory import cuda_cleanup
    from llmlab.workloads import synthetic_batch

    arm = "sdpa_cudnn"
    ref_L = max(PLAN["core"])
    batch = synthetic_batch(tok, ref_L, 1, "cuda:0")
    ref = _guarded(lambda: _measure_memory(_forward(model, batch), arm)).get("peak_extra_mib")
    del batch
    for L in PLAN["extended"]:
        predicted = None if ref is None else ref * (L / ref_L) * EXT_SAFETY_FACTOR + EXT_MARGIN_MIB
        if predicted is None or predicted > free_bytes / MIB:
            write({"type": "extended_skip", **where, "arm": arm, "L": L, "predicted_mib": predicted,
                   "free_after_load_mib": free_bytes / MIB})
            break
        batch = synthetic_batch(tok, L, 1, "cuda:0")
        call = _forward(model, batch)
        t0 = time.perf_counter()
        mem = _guarded(lambda: _measure_memory(call, arm))
        w = _window(sampler, t0, time.perf_counter(), baseline_shared)
        write({"type": "extended_memory", **where, "arm": arm, "L": L, "predicted_mib": predicted, **mem, **w})
        if mem["status"] != "ok" or w["spilled"]:
            break
        for rnd in range(PLAN["rounds"]):
            _require_ac(write, {**where, "L": L, "round": rnd})
            def timed():
                with arm_context(arm):
                    return _timed(call)
            t0 = time.perf_counter()
            rec = _guarded(timed)
            write({"type": "extended_timed", **where, "arm": arm, "L": L, "round": rnd, **rec,
                   **_window(sampler, t0, time.perf_counter(), baseline_shared)})
        del batch, call
        cuda_cleanup()


def profile_and_attribute(write, sampler) -> None:
    """Kernel-time breakdown and allocator-trace attribution (after all timing blocks)."""
    import torch
    from torch.profiler import ProfilerActivity, profile

    from llmlab.diagnostics.attention_probe import classify_backend
    from llmlab.loader import LoadConfig, load_model, unload
    from llmlab.memory import cuda_cleanup
    from llmlab.registry import get_model
    from llmlab.workloads import synthetic_batch

    spec = get_model(MODEL_KEY)
    for impl in ("eager", "sdpa"):
        _require_ac(write, {"phase": "profile", "impl": impl})
        loaded = load_model(spec, LoadConfig(precision="fp16", attn_implementation=impl))
        try:
            for arm in arms_for(impl):
                for L in PLAN["core"]:
                    batch = synthetic_batch(loaded.tokenizer, L, 1, "cuda:0")
                    call = _forward(loaded.model, batch)

                    def prof(arm=arm, call=call):
                        with arm_context(arm):
                            call()  # warm
                            torch.cuda.synchronize()
                            with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as p:
                                call()
                                torch.cuda.synchronize()
                        cats: dict[str, float] = {}
                        kernels = []
                        for evt in p.key_averages():
                            if "CUDA" not in str(getattr(evt, "device_type", "")):
                                continue
                            us = float(getattr(evt, "self_device_time_total", None)
                                       or getattr(evt, "self_cuda_time_total", 0.0))
                            cat = kernel_category(evt.key)
                            cats[cat] = cats.get(cat, 0.0) + us / 1000
                            kernels.append({"name": evt.key[:160], "ms": us / 1000, "count": evt.count,
                                            "category": cat})
                        kernels.sort(key=lambda k: -k["ms"])
                        return {"category_ms": cats, "kernel_total_ms": sum(cats.values()),
                                "top_kernels": kernels[:15],
                                "backend_observed": classify_backend([k["name"] for k in kernels])}
                    write({"type": "profile", "arm": arm, "L": L, **_guarded(prof)})
                    if L in PLAN["attribution"]:
                        def trace(arm=arm, call=call, L=L):
                            torch.cuda.synchronize()
                            torch.cuda.memory._record_memory_history(max_entries=200000, stacks="python")
                            try:
                                with arm_context(arm):
                                    out = call()
                                torch.cuda.synchronize()
                                del out
                                snap = torch.cuda.memory._snapshot()
                            finally:
                                torch.cuda.memory._record_memory_history(enabled=None)
                            events = snap.get("device_traces", [[]])[0]
                            return {"n_events": len(events), **attribute(events, L)}
                        write({"type": "attribution", "arm": arm, "L": L, **_guarded(trace)})
                    del batch, call
                    cuda_cleanup()
        finally:
            unload(loaded)
            cuda_cleanup()


def collect(resume: Path | None = None) -> Path:
    from llmlab.preflight import capture
    from llmlab.telemetry import TelemetrySampler
    from llmlab.hostcpu import describe
    from llmlab.provenance import code_state

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out = resume or (RESULTS_DIR / "diagnostics" / f"phase2d_backends_smoke_{stamp}" if PLAN["smoke"]
                     else OUT_ROOT / stamp)
    write = _Writer(out / "raw.jsonl")
    done, attempts = set(), {}
    if resume and (out / "raw.jsonl").exists():
        for line in (out / "raw.jsonl").read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            if r.get("type") == "block_start":
                attempts[r["block"]] = max(attempts.get(r["block"], 0), r["attempt"])
            if r.get("type") == "block_end":
                done.add(r["block"])
    write({"type": "session_start", "resume": bool(resume), "blocks_done": sorted(done),
           "plan_effective": {k: list(v) if isinstance(v, tuple) else v for k, v in PLAN.items()},
           "confirmatory": not PLAN["smoke"] and not PLAN["allow_battery"],
           "plan": block_plan(), "protocol": "docs/protocols/phase2d_attention_backends.md",
           "preflight": capture(manual={}, model_context=None, include_cpu_sample=True),
           "code_state": code_state(out / f"uncommitted_{stamp}.diff"), "host_cpu": describe()})
    with TelemetrySampler(interval_s=TELEMETRY_INTERVAL_S) as sampler:
        try:
            for block, impl in enumerate(block_plan()):
                if block in done:
                    continue
                run_block(block, impl, write, sampler, attempts.get(block, -1) + 1)
            if not any(json.loads(x).get("type") == "post_complete"
                       for x in (out / "raw.jsonl").read_text(encoding="utf-8").splitlines()):
                profile_and_attribute(write, sampler)
                write({"type": "post_complete"})
            write({"type": "session_end", "status": "complete"})
        except ACPowerLost as lost:
            write({"type": "session_end", "status": "stopped_ac_power_lost", "where": str(lost)})
        sampler.write_csv(out / "telemetry.csv")
    return out


# ------------------------------------------------------------------ analysis
def load_raw(run_dir: Path) -> list[dict[str, Any]]:
    return [json.loads(x) for x in (run_dir / "raw.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]


def complete_attempts(records: list[dict[str, Any]]) -> set[tuple[int, int]]:
    """(block, attempt) pairs that reached ``block_end``; the latest complete attempt per block wins."""
    latest: dict[int, int] = {}
    for r in records:
        if r.get("type") == "block_end":
            latest[r["block"]] = max(latest.get(r["block"], -1), r["attempt"])
    return set(latest.items())


def _usable(records, kind: str) -> list[dict[str, Any]]:
    keep = complete_attempts(records)
    return [r for r in records if r.get("type") == kind and (r.get("block"), r.get("attempt")) in keep]


def _thermal(r: dict[str, Any]) -> bool:
    return bool(set(r.get("throttle_reasons") or []) & {"hw_thermal_slowdown", "sw_thermal_slowdown", "hw_slowdown"})


def _times_by_block(timed, arm: str, L: int, exclude_thermal: bool = False) -> tuple[dict[str, list[float]], dict]:
    cell = [r for r in timed if r["arm"] == arm and r["L"] == L]
    ok = [r for r in cell if r["status"] == "ok"]
    spilled = [r for r in ok if r.get("spilled")]
    use = [r for r in ok if not r.get("spilled") and not (exclude_thermal and _thermal(r))]
    by: dict[str, list[float]] = {}
    for r in use:
        by.setdefault(str(r["block"]), []).append(r["cuda_ms"])
    counts = {"n_attempted": len(cell), "n_ok": len(ok), "n_spilled": len(spilled), "n_used": len(use),
              "not_evaluable": len(ok) == 0 or len(spilled) > len(ok) / 2}
    return by, counts


def ratio_test(timed, num: tuple[str, int], den: tuple[str, int], exclude_thermal: bool = False) -> dict[str, Any]:
    a, ca = _times_by_block(timed, *num, exclude_thermal)
    b, cb = _times_by_block(timed, *den, exclude_thermal)
    out: dict[str, Any] = {"numerator": {"arm": num[0], "L": num[1], **ca},
                           "denominator": {"arm": den[0], "L": den[1], **cb}}
    if ca["not_evaluable"] or cb["not_evaluable"] or not (set(a) & set(b)):
        out["status"] = "not_evaluable"
        return out
    point, lo, hi = stratified_ratio_bootstrap(a, b, CI_TWO_SIDED, N_BOOT, BOOT_SEED)
    out.update(status="ok", ratio=point, ci_low=lo, ci_high=hi, ci_level=CI_TWO_SIDED)
    return out


def decide_hd2(t: dict[str, Any]) -> str:
    if t["status"] != "ok":
        return "not evaluable"
    if t["ci_high"] < 1.0:
        return "supported"
    if t["ci_low"] > 1.0:
        return "contradicted"
    return "inconclusive"


def decide_hd3(t: dict[str, Any]) -> str:
    if t["status"] != "ok":
        return "not evaluable"
    if t["ci_low"] > H_D3_SUPPORT_LOWER:
        return "supported (anomaly not replicated)"
    if t["ci_high"] < H_D3_REPLICATED_UPPER:
        return "anomaly replicated"
    return "inconclusive"


def analyse(records: list[dict[str, Any]], numerics: dict[str, Any] | None = None) -> dict[str, Any]:
    timed, memory = _usable(records, "timed"), _usable(records, "memory")
    cold = _usable(records, "cold")
    sdpa_blocks = sorted({r["block"] for r in memory if r["impl"] == "sdpa"})
    blocks_complete = len({b for b, _ in complete_attempts(records)}) >= len(block_plan())
    start = next((r for r in records if r.get("type") == "session_start"), {})

    def mem(arm, L, block):
        rows = [r for r in memory if r["arm"] == arm and r["L"] == L and r["block"] == block and r["status"] == "ok"]
        return rows[-1]["peak_extra_mib"] if rows else None

    hd1_blocks = []
    for b in sdpa_blocks:
        c, d = mem("sdpa_cudnn", 4096, b), mem("sdpa_default", 4096, b)
        hd1_blocks.append({"block": b, "cudnn_mib": c, "default_mib": d,
                           "ratio": (c / d) if c is not None and d else None})
    ratios = [x["ratio"] for x in hd1_blocks]
    hd1 = ("not evaluable" if not ratios or None in ratios or not blocks_complete
           else "supported" if all(r <= H_D1_MAX_RATIO for r in ratios) else "not supported")

    hd2 = {L: ratio_test(timed, ("sdpa_cudnn", L), ("sdpa_default", L)) for L in (2048, 3072, 4096)}
    hd3 = ratio_test(timed, ("sdpa_cudnn", 4096), ("sdpa_cudnn", 2048))
    sens = {"H-D2": {L: ratio_test(timed, ("sdpa_cudnn", L), ("sdpa_default", L), True) for L in (2048, 3072, 4096)},
            "H-D3": ratio_test(timed, ("sdpa_cudnn", 4096), ("sdpa_cudnn", 2048), True)}

    profiles = [r for r in records if r.get("type") == "profile" and r.get("status") == "ok"]
    observed = {(r["arm"], r["L"]): r.get("backend_observed") for r in profiles}
    hd4_rows = []
    for L in CORE_LENGTHS:
        for b in sdpa_blocks:
            d, m = mem("sdpa_default", L, b), mem("sdpa_math", L, b)
            hd4_rows.append({"L": L, "block": b, "default_mib": d, "math_mib": m,
                             "rel_diff": (abs(d - m) / d) if d and m is not None else None,
                             "backend_default": observed.get(("sdpa_default", L)),
                             "backend_math": observed.get(("sdpa_math", L))})
    if not hd4_rows or any(r["rel_diff"] is None or r["backend_default"] is None for r in hd4_rows):
        hd4 = "not evaluable"
    else:
        hd4 = "supported" if all(r["rel_diff"] <= H_D4_MEMORY_TOL and r["backend_default"] == r["backend_math"]
                                 for r in hd4_rows) else "not supported"

    def cell_summary(rows, arm, L, key):
        vals = [r[key] for r in rows if r["arm"] == arm and r["L"] == L and r.get("status") == "ok"
                and not r.get("spilled") and r.get(key) is not None]
        statuses = {}
        for r in rows:
            if r["arm"] == arm and r["L"] == L:
                statuses[r.get("status")] = statuses.get(r.get("status"), 0) + 1
        return {"n": len(vals), "median": float(np.median(vals)) if vals else None,
                "mean": float(np.mean(vals)) if vals else None,
                "cv": float(np.std(vals, ddof=1) / np.mean(vals)) if len(vals) > 1 else None, "statuses": statuses}

    table = {arm: {L: {"time_ms": cell_summary(timed, arm, L, "cuda_ms"),
                       "cold_ms": cell_summary(cold, arm, L, "cuda_ms"),
                       "peak_extra_mib": cell_summary(memory, arm, L, "peak_extra_mib"),
                       "clock_mean_mhz": cell_summary(timed, arm, L, "gpu_clock_mean_mhz")["median"]}
                   for L in CORE_LENGTHS} for arm in ARMS}
    extended = {"timed": [r for r in records if r.get("type") == "extended_timed"],
                "memory": [r for r in records if r.get("type") in ("extended_memory", "extended_skip")]}
    ext_table = {}
    for L in EXTENDED_LENGTHS:
        ts = [r["cuda_ms"] for r in extended["timed"] if r["L"] == L and r["status"] == "ok" and not r.get("spilled")]
        ms = [r for r in extended["memory"] if r["L"] == L]
        if ts or ms:
            ext_table[L] = {"time_median_ms": float(np.median(ts)) if ts else None, "n_timed": len(ts),
                            "memory": [{k: m.get(k) for k in ("type", "block", "status", "peak_extra_mib",
                                                              "predicted_mib", "spilled")} for m in ms]}
    hd5 = (numerics or {}).get("H-D5", {"status": "numerics not yet collected"})
    # Exploratory (amendment A2): host placement of the launching thread per arm.
    host = {}
    for arm in ARMS:
        flags = [(r.get("host") or {}).get("on_performance_core") for r in timed if r["arm"] == arm]
        known = [f for f in flags if f is not None]
        host[arm] = {"n_calls": len(flags), "n_known": len(known),
                     "fraction_on_performance_core": (sum(known) / len(known)) if known else None}
    sens_pcore = {str(L): ratio_test([r for r in timed if (r.get("host") or {}).get("on_performance_core") is not False],
                                     ("sdpa_cudnn", L), ("sdpa_default", L)) for L in (2048, 3072, 4096)}
    return {
        "confirmatory_session": bool(start.get("confirmatory")),
        "blocks_complete": blocks_complete,
        "block_plan": block_plan(),
        "family": {"n_tests": N_TESTS, "alpha_b": ALPHA_B, "ci_two_sided": CI_TWO_SIDED, "ci_equivalence": CI_EQUIVALENCE},
        "H-D1": {"decision": hd1, "blocks": hd1_blocks, "threshold": H_D1_MAX_RATIO},
        "H-D2": {str(L): {**t, "decision": decide_hd2(t)} for L, t in hd2.items()},
        "H-D3": {**hd3, "decision": decide_hd3(hd3)},
        "H-D4": {"decision": hd4, "rows": hd4_rows},
        "H-D5": hd5,
        "thermal_sensitivity": {"H-D2": {str(L): {**t, "decision": decide_hd2(t)} for L, t in sens["H-D2"].items()},
                                "H-D3": {**sens["H-D3"], "decision": decide_hd3(sens["H-D3"])}},
        "host_placement": host,
        "exploratory_sensitivity_performance_core_only": {"H-D2": {L: {**t, "decision": decide_hd2(t)}
                                                                   for L, t in sens_pcore.items()}},
        "table": table,
        "extended_cudnn": ext_table,
        "profiles": [{k: r.get(k) for k in ("arm", "L", "category_ms", "kernel_total_ms", "backend_observed",
                                             "top_kernels")} for r in profiles],
        "attribution": [r for r in records if r.get("type") == "attribution"],
        "events": {"cooldowns": [r for r in records if r.get("type") == "cooldown"],
                   "ac_power_lost": [r for r in records if r.get("type") == "ac_power_lost"],
                   "non_ok": [{k: r.get(k) for k in ("type", "arm", "L", "block", "status", "error")}
                              for r in records if r.get("status") not in (None, "ok")]},
    }


def _f(x: Any, spec: str = ".3g") -> str:
    return "n/a" if x is None else format(x, spec)


def report_markdown(res: dict[str, Any]) -> str:
    lines = ["# Phase 2D-F attention backends: confirmatory report", "",
             "Protocol: `docs/protocols/phase2d_attention_backends.md`. Generated by "
             "`llmlab.confirmatory.attention_backends analyse`.", "",
             f"All four blocks complete: **{res['blocks_complete']}**. Block order: {res['block_plan']}. "
             f"Confirmatory session (AC power, registered plan): **{res['confirmatory_session']}**.", "",
             "## Hypotheses", "", "| ID | Comparison | Estimate | CI | Decision |", "|---|---|---|---|---|"]
    hd1 = res["H-D1"]
    lines.append(f"| H-D1 | cuDNN / default peak extra MiB at L=4096 (per block) | "
                 f"{', '.join(_f(b['ratio']) for b in hd1['blocks'])} | deterministic | {hd1['decision']} |")
    for L, t in res["H-D2"].items():
        lines.append(f"| H-D2 L={L} | cuDNN / default prefill time | {_f(t.get('ratio'))} | "
                     f"[{_f(t.get('ci_low'))}, {_f(t.get('ci_high'))}] | {t['decision']} |")
    t = res["H-D3"]
    lines.append(f"| H-D3 | cuDNN time L=4096 / L=2048 | {_f(t.get('ratio'))} | "
                 f"[{_f(t.get('ci_low'))}, {_f(t.get('ci_high'))}] | {t['decision']} |")
    lines.append(f"| H-D4 | explicit math vs default (memory, kernels) | | deterministic | {res['H-D4']['decision']} |")
    hd5 = res["H-D5"]
    if "tasks" in hd5:
        for task, r in hd5["tasks"].items():
            lines.append(f"| H-D5 {task} | accuracy cuDNN − eager (pp) | {_f(r['diff_pp'])} | "
                         f"[{_f(r['equiv_ci_pp'][0])}, {_f(r['equiv_ci_pp'][1])}] | {r['decision']} |")
    else:
        lines.append(f"| H-D5 | downstream accuracy | | | {hd5.get('status')} |")
    lines += ["", f"Two-sided CIs at {res['family']['ci_two_sided']:.2%}; equivalence CIs at "
              f"{res['family']['ci_equivalence']:.2%} (Bonferroni over {res['family']['n_tests']} tests).", "",
              "## Prefill time (CUDA events, ms, median of non-spilled timed calls) and peak extra memory (MiB)", "",
              "| arm | " + " | ".join(f"L={L}" for L in CORE_LENGTHS) + " |",
              "|---|" + "---|" * len(CORE_LENGTHS)]
    for arm in ARMS:
        cells = []
        for L in CORE_LENGTHS:
            c = res["table"][arm][L]
            cells.append(f"{_f(c['time_ms']['median'], '.1f')} ms / {_f(c['peak_extra_mib']['median'], '.0f')} MiB")
        lines.append(f"| {arm} | " + " | ".join(cells) + " |")
    lines += ["", "## Extended cuDNN lengths (exploratory)", ""]
    for L, e in res["extended_cudnn"].items():
        lines.append(f"* L={L}: median {_f(e['time_median_ms'], '.1f')} ms (n={e['n_timed']}); memory {e['memory']}")
    lines += ["", "## Kernel time by category (ms, one profiled call)", ""]
    for p in res["profiles"]:
        if p["arm"] == "sdpa_cudnn" or p["L"] in (2048, 4096):
            cats = ", ".join(f"{k} {v:.1f}" for k, v in sorted((p["category_ms"] or {}).items()))
            lines.append(f"* {p['arm']} L={p['L']}: total {_f(p['kernel_total_ms'], '.1f')} ms ({cats}); "
                         f"backend {p['backend_observed']}")
    lines += ["", "## Memory attribution at the allocation peak (O1)", ""]
    for a in res["attribution"]:
        if a.get("status") != "ok":
            lines.append(f"* {a['arm']} L={a['L']}: {a.get('status')} {a.get('error', '')}")
            continue
        top = "; ".join(f"{g['label']} ×{g['count']} = {g['mib']:.0f} MiB" for g in a["groups"][:6])
        lines.append(f"* {a['arm']} L={a['L']}: tracked peak {a['peak_tracked_mib']:.0f} MiB, named "
                     f"{_f(a['named_fraction'], '.1%')} (explained: {a['explained']}). Top: {top}")
    ev = res["events"]
    lines += ["", "## Events", "", f"* Cool-downs: {len(ev['cooldowns'])}; AC power lost: {len(ev['ac_power_lost'])}; "
              f"non-ok records: {len(ev['non_ok'])}"]
    for r in ev["non_ok"][:20]:
        lines.append(f"  * {r}")
    return "\n".join(lines) + "\n"


def make_figures(res: dict[str, Any], out_dir: Path) -> list[Path]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for arm in ARMS:
        xs = list(CORE_LENGTHS)
        mem = [res["table"][arm][L]["peak_extra_mib"]["median"] for L in xs]
        tim = [res["table"][arm][L]["time_ms"]["median"] for L in xs]
        if arm == "sdpa_cudnn":
            for L, e in sorted(res["extended_cudnn"].items()):
                ok = [m.get("peak_extra_mib") for m in e["memory"] if m.get("status") == "ok"]
                if ok and e["time_median_ms"] is not None:
                    xs = xs + [L]
                    mem = mem + [float(np.median(ok))]
                    tim = tim + [e["time_median_ms"]]
        style = "--" if arm in EXPLORATORY_ARMS else "-"
        axes[0].plot(xs, mem, style, marker="o", label=arm)
        axes[1].plot(xs, tim, style, marker="o", label=arm)
    for ax, title, ylab in ((axes[0], "Peak extra prefill memory", "MiB above weights"),
                            (axes[1], "Prefill time (CUDA events, median)", "ms")):
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.set_xlabel("prompt length L (tokens)")
        ax.set_ylabel(ylab)
        ax.set_title(title)
        ax.grid(alpha=0.3, which="both")
    axes[1].legend(fontsize=8)
    fig.suptitle("Qwen2.5-0.5B FP16, B = 1, RTX 3050 Laptop 4 GiB, AC power (Phase 2D-F)", fontsize=10)
    fig.tight_layout()
    paths = []
    for ext in ("png", "svg", "pdf"):
        p = out_dir / f"attention_backends.{ext}"
        fig.savefig(p, dpi=200)
        paths.append(p)
    plt.close(fig)
    return paths


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Phase 2D-F attention backend study")
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("collect")
    c.add_argument("--resume", type=Path)
    c.add_argument("--allow-battery", action="store_true", help="for smoke tests only; data are then exploratory")
    c.add_argument("--smoke", action="store_true", help="tiny plan written under results/diagnostics; not confirmatory")
    a = sub.add_parser("analyse")
    a.add_argument("run_dir", type=Path)
    args = ap.parse_args(argv)
    if args.cmd == "collect":
        PLAN["allow_battery"] = args.allow_battery
        if args.smoke:
            PLAN.update(SMOKE_PLAN)
        if _ac_power() is False and not args.allow_battery:
            print("refusing to start: on battery power (protocol section 5)")
            return 6
        from llmlab.benchlock import benchmark_lock

        with benchmark_lock("attention_backends collect"):
            print(collect(args.resume))
        return 0
    records = load_raw(args.run_dir)
    numerics_path = args.run_dir / "numerics" / "numerics_summary.json"
    numerics = json.loads(numerics_path.read_text(encoding="utf-8")) if numerics_path.exists() else None
    res = analyse(records, numerics)
    derived = args.run_dir / "derived"
    derived.mkdir(exist_ok=True)
    (derived / "attention_backends.json").write_text(json.dumps(res, indent=2, default=str), encoding="utf-8")
    (derived / "report.md").write_text(report_markdown(res), encoding="utf-8")
    make_figures(res, derived)
    print((derived / "report.md").read_text(encoding="utf-8"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
