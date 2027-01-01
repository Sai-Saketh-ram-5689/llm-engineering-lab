"""Phase 2: inference performance experiments.

Design:

* A plan is a list of groups, one per (model, load configuration). Each
  group's trials are the full factorial of the workload grid times the
  repetitions. Loading happens once per group, which keeps load time out of
  the trial measurements and makes the group the unit of OOM recovery.
* Group order and trial order within each group are shuffled with seeds
  derived from the config seed. ``protocol.block_on`` keeps paired
  conditions (for example ``use_cache`` on/off) adjacent in random
  within-block order. Planning is pure and unit-tested.
* A ``preflight`` record captures the host state at session start and before
  every group load (llmlab.preflight). Unreadable items are listed explicitly.
* After a load, the first generation is recorded as a ``cold_probe``.
  Warm-ups follow and are recorded as ``warmup``. Only ``measured`` records
  feed the statistics.
* Every outcome is appended to ``trials.jsonl``: success, OOM, timeout,
  skipped_preflight (predicted not to fit) and error. Nothing is dropped.
* Guards (all optional, all recorded): AC power required, GPU temperature
  cool-down, per-trial timeout, memory preflight.
* ``protocol.mode: capacity`` orders trials ascending and stops a group at
  its first OOM/timeout.
"""

from __future__ import annotations

import logging
import random
import time
import traceback
from dataclasses import dataclass, field
from itertools import groupby, product
from typing import Any

from llmlab.loader import LoadConfig, LoadedModel, load_model, unload
from llmlab.memory import MIB, cuda_cleanup, estimate_fit, is_oom_error
from llmlab.registry import ModelSpec, load_registry, local_snapshot
from llmlab.telemetry import TelemetrySampler
from llmlab.timing import TimingStreamer, token_metrics
from llmlab.tracking import RunStore, stable_hash
from llmlab.workloads import synthetic_batch

log = logging.getLogger("llmlab.perf")

DEFAULT_PROTOCOL: dict[str, Any] = {
    "repetitions": 3,
    "warmup_runs": 2,
    "warmup_all_conditions": False,
    "cold_start_probe": True,
    "randomize_trial_order": True,
    "randomize_group_order": True,
    "mode": "grid",  # or "capacity"
    "max_consecutive_errors": 3,
    "block_on": [],  # condition keys whose levels are run back-to-back (pairing)
    "require_ac_power": False,
    "max_gpu_temp_c": None,  # cool down before a trial when above this
    "cooldown_target_c": None,
    "max_cooldown_s": 300,
    "trial_timeout_s": None,
    "memory_preflight": "off",  # or "skip_exceeding"
    "spill_threshold_mib": 64,  # direct spill: shared-usage increase above this
    "min_available_ram_mib": None,  # stop the group (recorded) below this system RAM
}

SPILL_DIRECT = "direct_windows_counter"
SPILL_INFERRED = "inferred_reserved_gt_dedicated"


class PreflightAbort(RuntimeError):
    """Raised when a pre-registered environment condition is not met."""


@dataclass(frozen=True)
class Trial:
    """One planned measurement."""

    trial_key: str
    group_key: str
    condition: dict[str, Any]
    repetition: int


@dataclass
class Group:
    """All trials that share one loaded model."""

    group_key: str
    model_key: str
    load_config: LoadConfig
    trials: list[Trial] = field(default_factory=list)


# --------------------------------------------------------------------- planning
def protocol_of(config: dict[str, Any]) -> dict[str, Any]:
    """Protocol with defaults applied."""
    return {**DEFAULT_PROTOCOL, **config.get("protocol", {})}


def _workload_grid(workload: dict[str, Any]) -> list[dict[str, Any]]:
    decoding = workload.get("decoding", {"do_sample": False})
    return [
        {
            "input_tokens": int(i),
            "output_tokens": int(o),
            "batch_size": int(b),
            "use_cache": bool(c),
            "decoding": decoding,
            "force_output_length": bool(workload.get("force_output_length", True)),
        }
        for i, o, b, c in product(
            workload["input_tokens"],
            workload["output_tokens"],
            workload.get("batch_sizes", [1]),
            workload.get("use_cache", [True]),
        )
    ]


def _block_order(trials: list[Trial], block_on: list[str], rng: random.Random) -> list[Trial]:
    """Shuffle blocks of trials that differ only in ``block_on`` keys."""

    def block_key(t: Trial) -> str:
        reduced = {k: v for k, v in t.condition.items() if k not in block_on}
        return stable_hash({"c": reduced, "rep": t.repetition})

    ordered = sorted(trials, key=block_key)
    blocks = [list(g) for _, g in groupby(ordered, key=block_key)]
    rng.shuffle(blocks)
    out: list[Trial] = []
    for block in blocks:
        rng.shuffle(block)
        out.extend(block)
    return out


def build_plan(config: dict[str, Any]) -> list[Group]:
    """Expand a config into ordered groups of trials (deterministic)."""
    protocol = protocol_of(config)
    seed = int(config.get("seed", 0))
    grid = _workload_grid(config["workload"])
    excluded = {(e["model"], e["load_config"]) for e in config.get("exclude_groups", [])}
    groups: list[Group] = []
    for model_key in config["models"]:
        for raw_cfg in config["load_configs"]:
            cfg = LoadConfig(**raw_cfg)
            cfg.validate()
            if (model_key, cfg.label) in excluded:
                continue
            group_key = stable_hash({"model": model_key, "load": raw_cfg})
            group = Group(group_key=group_key, model_key=model_key, load_config=cfg)
            for condition in grid:
                full = {"model": model_key, "load_config": cfg.label, **condition}
                for rep in range(int(protocol["repetitions"])):
                    key = stable_hash({"group": group_key, "condition": full, "rep": rep})
                    group.trials.append(Trial(key, group_key, full, rep))
            rng = random.Random(f"{seed}:{group_key}")
            if protocol["mode"] == "capacity":
                group.trials.sort(
                    key=lambda t: (
                        t.condition["batch_size"],
                        t.condition["input_tokens"],
                        t.condition["output_tokens"],
                        t.repetition,
                    )
                )
            elif protocol["block_on"]:
                group.trials = _block_order(group.trials, list(protocol["block_on"]), rng)
            elif protocol["randomize_trial_order"]:
                rng.shuffle(group.trials)
            groups.append(group)
    if protocol["randomize_group_order"] and protocol["mode"] != "capacity":
        random.Random(f"{seed}:groups").shuffle(groups)
    return groups


# -------------------------------------------------------------------- guards
def ac_power() -> bool | None:
    """True on AC, False on battery, None when unknown (desktop)."""
    try:
        import psutil

        battery = psutil.sensors_battery()
    except Exception:  # noqa: BLE001
        return None
    return None if battery is None else bool(battery.power_plugged)


def _low_ram(protocol: dict[str, Any]) -> float | None:
    """Available system RAM in MiB when below the protocol floor, else None."""
    floor = protocol.get("min_available_ram_mib")
    if not floor:
        return None
    try:
        import psutil

        available = psutil.virtual_memory().available / MIB
    except Exception:  # noqa: BLE001
        return None
    return available if available < floor else None


def _cooldown(sampler: TelemetrySampler | None, protocol: dict[str, Any]) -> dict[str, Any]:
    limit, target = protocol["max_gpu_temp_c"], protocol["cooldown_target_c"]
    if sampler is None or limit is None:
        return {}
    temp = sampler.gpu_temperature()
    if temp is None or temp < limit:
        return {"pre_trial_gpu_temp_c": temp}
    target = target if target is not None else limit - 10
    start = time.perf_counter()
    while temp is not None and temp > target and time.perf_counter() - start < protocol["max_cooldown_s"]:
        time.sleep(2.0)
        temp = sampler.gpu_temperature()
    waited = time.perf_counter() - start
    return {
        "pre_trial_gpu_temp_c": temp,
        "cooldown_s": waited,
        "cooldown_reached_target": temp is not None and temp <= target,
    }


# -------------------------------------------------------------------- execution
def _measure(
    loaded: LoadedModel,
    condition: dict[str, Any],
    sampler: TelemetrySampler | None,
    seed: int,
    protocol: dict[str, Any],
) -> dict[str, Any]:
    """Run one generation and return raw measurements (may raise OOM)."""
    import torch

    use_cuda = loaded.config.device != "cpu"
    tokenizer, model = loaded.tokenizer, loaded.model
    batch = synthetic_batch(
        tokenizer, condition["input_tokens"], condition["batch_size"], loaded.input_device
    )
    out_tokens = condition["output_tokens"]
    decoding = dict(condition.get("decoding") or {})
    do_sample = bool(decoding.pop("do_sample", False))
    gen_kwargs: dict[str, Any] = {
        "max_new_tokens": out_tokens,
        "do_sample": do_sample,
        "use_cache": condition["use_cache"],
        "pad_token_id": tokenizer.pad_token_id,
    }
    if condition.get("force_output_length", True):
        gen_kwargs["min_new_tokens"] = out_tokens
    if protocol.get("trial_timeout_s"):
        # Bounds the decode loop only; prefill cannot be interrupted.
        gen_kwargs["max_time"] = float(protocol["trial_timeout_s"])
    if do_sample:
        gen_kwargs.update(decoding)
        torch.manual_seed(seed)

    streamer = TimingStreamer()
    counters_before = sampler.gpu_memory_counters() if sampler else None
    if use_cuda:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        mem_before = torch.cuda.memory_allocated()
    energy0 = sampler.energy_mj() if sampler else None
    wall0 = time.time()
    t0 = time.perf_counter()
    with torch.inference_mode(), loaded.config.sdpa_context():
        output = model.generate(**batch, streamer=streamer, **gen_kwargs)
    if use_cuda:
        torch.cuda.synchronize()
    t1 = time.perf_counter()
    energy1 = sampler.energy_mj() if sampler else None
    counters_after = sampler.gpu_memory_counters() if sampler else None

    input_len = batch["input_ids"].shape[1]
    generated = int(output.shape[1] - input_len)
    metrics = token_metrics(
        t0, t1, streamer.timestamps, condition["input_tokens"], condition["batch_size"]
    )
    record: dict[str, Any] = {
        **metrics,
        "generated_tokens_per_sequence": generated,
        "output_length_ok": (
            generated == out_tokens if condition.get("force_output_length", True) else None
        ),
        "start_wall": wall0,
        "start_perf": t0,
        "end_perf": t1,
        "win_gpu_counters_before": counters_before,
        "win_gpu_counters_after": counters_after,
    }
    # Per-request latency: every sequence in the batch completes at E2E.
    record["request_latency_ms"] = metrics["e2e_ms"]
    if metrics.get("e2e_ms"):
        record["per_sequence_output_tokens_per_s"] = generated / (metrics["e2e_ms"] / 1000)
    if use_cuda:
        dedicated = torch.cuda.get_device_properties(0).total_memory
        peak_reserved = torch.cuda.max_memory_reserved()
        record.update(
            {
                "mem_before_mib": mem_before / MIB,
                "peak_allocated_mib": torch.cuda.max_memory_allocated() / MIB,
                "peak_reserved_mib": peak_reserved / MIB,
                "peak_additional_mib": (torch.cuda.max_memory_allocated() - mem_before) / MIB,
                "dedicated_vram_mib": dedicated / MIB,
                # Inferred spill: reserved > dedicated VRAM is only possible
                # with driver sysmem fallback. It misses partial spill.
                "exceeds_dedicated_vram": peak_reserved > dedicated,
            }
        )
    if sampler is not None:
        window = sampler.window_stats(t0, t1, energy0, energy1)
        record.update(window)
        total_out = generated * condition["batch_size"]
        if window.get("gpu_energy_j") is not None and total_out > 0:
            record["gpu_energy_per_output_token_j"] = window["gpu_energy_j"] / total_out
        record.update(_spill(counters_before, window, counters_after, protocol))
    timeout = protocol.get("trial_timeout_s")
    record["timed_out"] = bool(timeout and metrics["e2e_ms"] / 1000 > timeout)
    return record


def _spill(
    before: dict[str, Any] | None,
    window: dict[str, Any],
    after: dict[str, Any] | None,
    protocol: dict[str, Any],
) -> dict[str, Any]:
    """Direct spill measurement from Windows 'Shared Usage' counters."""
    if not before or before.get("proc_shared_mib") is None:
        return {"spill_method": SPILL_INFERRED, "spill_direct_mib": None, "spill_detected_direct": None}
    base = before["proc_shared_mib"]
    peaks = [v for v in (window.get("win_proc_shared_max_mib"), (after or {}).get("proc_shared_mib")) if v is not None]
    peak = max(peaks) if peaks else base
    delta = peak - base
    return {
        "spill_method": SPILL_DIRECT,
        "spill_direct_mib": delta,
        "spill_detected_direct": delta > float(protocol["spill_threshold_mib"]),
    }


def _base_record(store_kind: str, group: Group, spec: ModelSpec) -> dict[str, Any]:
    return {
        "record_type": store_kind,
        "group_key": group.group_key,
        "model": spec.key,
        "repo_id": spec.repo_id,
        "revision": spec.revision,
        "load_config": group.load_config.label,
        "load_config_detail": group.load_config.__dict__,
    }


def _available_vram_mib() -> float | None:
    try:
        import torch

        if torch.cuda.is_available():
            free, _ = torch.cuda.mem_get_info()
            return free / MIB
    except ImportError:
        pass
    return None


def record_preflight(
    store: RunStore,
    config: dict[str, Any],
    manual: dict[str, str] | None,
    model_context: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Capture and append a preflight record; enforce the AC-power rule."""
    from llmlab.preflight import capture

    protocol = protocol_of(config)
    merged_manual = {**(config.get("manual_environment") or {}), **(manual or {})}
    snapshot = capture(manual=merged_manual, model_context=model_context)
    on_ac = ac_power()
    ok = not (protocol["require_ac_power"] and on_ac is False)
    store.append_trial(
        {
            "record_type": "preflight",
            "trial_key": stable_hash({"preflight": snapshot["captured_at"], "ctx": model_context}),
            "status": "success" if ok else "aborted",
            "scope": "group" if model_context else "session",
            "ac_power": on_ac,
            "preflight": snapshot,
            "abort_reason": None if ok else "require_ac_power: running on battery",
        }
    )
    if not ok:
        raise PreflightAbort("Pre-registered condition failed: AC power required but on battery")
    return snapshot


def run(
    config: dict[str, Any],
    store: RunStore,
    manual: dict[str, str] | None = None,
) -> dict[str, int]:
    """Execute (or resume) a performance run. Returns outcome counts."""
    protocol = protocol_of(config)
    seed = int(config.get("seed", 0))
    registry = load_registry()
    plan = build_plan(config)
    done = store.completed_keys()
    prior = store.trials()
    failed_loads = {
        r["group_key"]
        for r in prior
        if r.get("record_type") == "load" and r.get("status") == "oom"
    }
    counts = {"success": 0, "oom": 0, "error": 0, "timeout": 0, "skipped_preflight": 0, "skipped_done": 0}
    telemetry_cfg = config.get("telemetry", {"enabled": True, "interval_ms": 100})
    load_index = 0

    record_preflight(store, config, manual)
    store.set_status("running")
    for group in plan:
        spec = registry[group.model_key]
        remaining = [t for t in group.trials if t.trial_key not in done]
        counts["skipped_done"] += len(group.trials) - len(remaining)
        if not remaining:
            continue
        if group.group_key in failed_loads:
            log.warning("Skipping %s/%s: earlier load OOM", spec.key, group.load_config.label)
            continue
        if local_snapshot(spec) is None:
            store.append_trial(
                {
                    **_base_record("load", group, spec),
                    "trial_key": stable_hash({"group": group.group_key, "load": "missing"}),
                    "status": "error",
                    "phase": "load",
                    "error": "pinned revision not in local cache; download explicitly first",
                }
            )
            counts["error"] += 1
            continue

        available = _available_vram_mib() if group.load_config.device == "gpu" else None
        max_ctx = max(t.condition["input_tokens"] + t.condition["output_tokens"] for t in remaining)
        max_batch = max(t.condition["batch_size"] for t in remaining)
        estimate = estimate_fit(
            spec, group.load_config.precision, group.load_config.quantization, max_ctx, max_batch, available
        )
        store.log("info", "memory estimate", group=group.group_key, estimate=estimate.__dict__)
        record_preflight(
            store,
            config,
            manual,
            model_context={
                "model": spec.key,
                "repo_id": spec.repo_id,
                "revision": spec.revision,
                "load_config": group.load_config.__dict__,
                "quantization": group.load_config.quantization,
                "attn_implementation_requested": group.load_config.attn_implementation,
                "memory_estimate_at_max_condition": estimate.__dict__,
            },
        )

        sampler: TelemetrySampler | None = None
        loaded: LoadedModel | None = None
        try:
            if telemetry_cfg.get("enabled", True):
                sampler = TelemetrySampler(interval_s=telemetry_cfg.get("interval_ms", 100) / 1000)
                sampler.start()

            load_index += 1
            load_record = {
                **_base_record("load", group, spec),
                "trial_key": stable_hash({"group": group.group_key, "load": load_index, "t": time.time()}),
                "load_index_in_process": load_index,
                "memory_estimate": estimate.__dict__,
            }
            try:
                loaded = load_model(spec, group.load_config)
            except Exception as error:  # noqa: BLE001 - recorded, not swallowed
                oom = is_oom_error(error)
                load_record.update(
                    status="oom" if oom else "error",
                    phase="load",
                    error=str(error)[:2000],
                    traceback=None if oom else traceback.format_exc()[-4000:],
                )
                if oom:
                    load_record["trial_key"] = stable_hash({"group": group.group_key, "load": "oom"})
                store.append_trial(load_record)
                counts["oom" if oom else "error"] += 1
                cuda_cleanup()
                continue
            load_record["gpu_counters_after_load"] = sampler.gpu_memory_counters() if sampler else None
            store.append_trial({**load_record, "status": "success", **loaded.metadata})

            reference = min(remaining, key=lambda t: (t.condition["input_tokens"], t.condition["batch_size"]))
            if protocol["cold_start_probe"]:
                _run_one(store, group, spec, loaded, sampler, reference, "cold_probe", seed, counts, protocol)
            for i in range(int(protocol["warmup_runs"])):
                _run_one(store, group, spec, loaded, sampler, reference, "warmup", seed + i, counts, protocol)
            if protocol["warmup_all_conditions"]:
                # One unmeasured run per distinct condition, so allocator growth
                # and kernel selection for large shapes happen before measuring.
                distinct: dict[str, Trial] = {}
                for t in remaining:
                    distinct.setdefault(stable_hash(t.condition), t)
                order = list(distinct.values())
                random.Random(f"{seed}:warm:{group.group_key}").shuffle(order)
                for t in order:
                    _run_one(store, group, spec, loaded, sampler, t, "warmup", seed, counts, protocol)

            consecutive_errors = 0
            for trial in remaining:
                low_ram = _low_ram(protocol)
                if low_ram is not None:
                    store.append_trial({
                        **_base_record("measured", group, spec),
                        "trial_key": trial.trial_key, "condition": trial.condition,
                        "repetition": trial.repetition, "status": "skipped_low_ram",
                        "available_ram_mib": low_ram,
                    })
                    counts["skipped_low_ram"] = counts.get("skipped_low_ram", 0) + 1
                    store.log("warning", "stopping group: system RAM below floor", available_mib=low_ram)
                    break
                if protocol["require_ac_power"] and ac_power() is False:
                    store.log("error", "AC power lost; stopping session", trial=trial.trial_key)
                    raise PreflightAbort("AC power lost during session")
                if protocol["memory_preflight"] == "skip_exceeding":
                    c = trial.condition
                    fit = estimate_fit(
                        spec, group.load_config.precision, group.load_config.quantization,
                        c["input_tokens"] + c["output_tokens"], c["batch_size"], available,
                    )
                    if fit.verdict == "exceeds":
                        store.append_trial({
                            **_base_record("measured", group, spec),
                            "trial_key": trial.trial_key, "condition": c, "repetition": trial.repetition,
                            "status": "skipped_preflight", "memory_estimate": fit.__dict__,
                        })
                        counts["skipped_preflight"] += 1
                        continue
                outcome = _run_one(
                    store, group, spec, loaded, sampler, trial, "measured",
                    seed + trial.repetition, counts, protocol,
                )
                consecutive_errors = consecutive_errors + 1 if outcome == "error" else 0
                if outcome in ("oom", "timeout") and protocol["mode"] == "capacity":
                    store.log("info", f"capacity: stopping group at first {outcome}", condition=trial.condition)
                    break
                if consecutive_errors >= int(protocol["max_consecutive_errors"]):
                    store.log("error", "aborting group after consecutive errors", group=group.group_key)
                    break
        finally:
            unload(loaded)
            if sampler is not None:
                sampler.stop()
                sampler.write_csv(store.telemetry_path)
    return counts


def _run_one(
    store: RunStore,
    group: Group,
    spec: ModelSpec,
    loaded: LoadedModel,
    sampler: TelemetrySampler | None,
    trial: Trial,
    kind: str,
    seed: int,
    counts: dict[str, int],
    protocol: dict[str, Any],
) -> str:
    """Execute one generation, append its record, and return the status."""
    record = {
        **_base_record(kind, group, spec),
        "trial_key": trial.trial_key if kind == "measured" else stable_hash(
            {"group": group.group_key, "kind": kind, "seed": seed, "t": time.time()}
        ),
        "condition": trial.condition,
        "repetition": trial.repetition,
        "seed": seed,
    }
    record.update(_cooldown(sampler, protocol))
    try:
        record.update(_measure(loaded, trial.condition, sampler, seed, protocol))
        record["status"] = "timeout" if record.get("timed_out") else "success"
    except Exception as error:  # noqa: BLE001 - every failure is recorded
        oom = is_oom_error(error)
        record.update(
            status="oom" if oom else "error",
            phase="generate",
            error=str(error)[:2000],
            traceback=None if oom else traceback.format_exc()[-4000:],
        )
        cuda_cleanup()
    store.append_trial(record)
    if kind == "measured":
        counts[record["status"]] = counts.get(record["status"], 0) + 1
    status = record["status"]
    if kind == "measured":
        c = trial.condition

        def fmt(key: str, spec_: str) -> str:
            value = record.get(key)
            return "n/a" if value is None else format(value, spec_)

        log.info(
            "%s %s in=%s out=%s bs=%s cache=%s rep=%s -> %s | TTFT %s ms | TPOT %s ms | %s tok/s",
            spec.key, group.load_config.label, c["input_tokens"], c["output_tokens"], c["batch_size"],
            c["use_cache"], trial.repetition, status, fmt("ttft_ms", ".1f"), fmt("tpot_ms", ".2f"),
            fmt("e2e_output_tokens_per_s", ".1f"),
        )
    return status
