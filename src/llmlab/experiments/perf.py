"""Phase 2: inference performance experiments.

Design:

* A plan is a list of groups, one per (model, load configuration). Each
  group's trials are the full factorial of the workload grid times the
  repetitions. Loading happens once per group, which keeps load time out of
  the trial measurements and makes the group the unit of OOM recovery.
* Group order and trial order within each group are shuffled with seeds
  derived from the config seed. Planning is pure and unit-tested.
* After a load, the first generation is recorded as a ``cold_probe``.
  Warm-ups follow and are recorded as ``warmup``. Only ``measured`` records
  feed the statistics.
* Every outcome is appended to ``trials.jsonl``: success, OOM (with the
  phase it occurred in) and other errors with a traceback. Nothing is dropped.
* Resume skips trials whose key is already recorded as success or OOM.
* ``protocol.mode: capacity`` orders trials ascending and stops a group at
  its first OOM, to find the largest successful input length or batch size.
"""

from __future__ import annotations

import logging
import random
import time
import traceback
from dataclasses import dataclass, field
from itertools import product
from typing import Any

from llmlab.loader import LoadConfig, LoadedModel, load_model, unload
from llmlab.memory import MIB, cuda_cleanup, estimate_fit, is_oom_error
from llmlab.registry import ModelSpec, load_registry, local_snapshot
from llmlab.telemetry import TelemetrySampler
from llmlab.timing import TimingStreamer, token_metrics
from llmlab.tracking import RunStore, stable_hash
from llmlab.workloads import synthetic_batch

log = logging.getLogger("llmlab.perf")

DEFAULT_PROTOCOL = {
    "repetitions": 3,
    "warmup_runs": 2,
    "cold_start_probe": True,
    "randomize_trial_order": True,
    "randomize_group_order": True,
    "mode": "grid",  # or "capacity"
    "max_consecutive_errors": 3,
}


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


def build_plan(config: dict[str, Any]) -> list[Group]:
    """Expand a config into ordered groups of trials (deterministic)."""
    protocol = {**DEFAULT_PROTOCOL, **config.get("protocol", {})}
    seed = int(config.get("seed", 0))
    grid = _workload_grid(config["workload"])
    groups: list[Group] = []
    for model_key in config["models"]:
        for raw_cfg in config["load_configs"]:
            cfg = LoadConfig(**raw_cfg)
            cfg.validate()
            group_key = stable_hash({"model": model_key, "load": raw_cfg})
            group = Group(group_key=group_key, model_key=model_key, load_config=cfg)
            for condition in grid:
                full = {"model": model_key, "load_config": cfg.label, **condition}
                for rep in range(int(protocol["repetitions"])):
                    key = stable_hash({"group": group_key, "condition": full, "rep": rep})
                    group.trials.append(Trial(key, group_key, full, rep))
            if protocol["mode"] == "capacity":
                group.trials.sort(
                    key=lambda t: (
                        t.condition["batch_size"],
                        t.condition["input_tokens"],
                        t.condition["output_tokens"],
                        t.repetition,
                    )
                )
            elif protocol["randomize_trial_order"]:
                random.Random(f"{seed}:{group_key}").shuffle(group.trials)
            groups.append(group)
    if protocol["randomize_group_order"] and protocol["mode"] != "capacity":
        random.Random(f"{seed}:groups").shuffle(groups)
    return groups


# -------------------------------------------------------------------- execution
def _measure(
    loaded: LoadedModel,
    condition: dict[str, Any],
    sampler: TelemetrySampler | None,
    seed: int,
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
    if do_sample:
        gen_kwargs.update(decoding)
        torch.manual_seed(seed)

    streamer = TimingStreamer()
    if use_cuda:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        mem_before = torch.cuda.memory_allocated()
    energy0 = sampler.energy_mj() if sampler else None
    wall0 = time.time()
    t0 = time.perf_counter()
    with torch.inference_mode():
        output = model.generate(**batch, streamer=streamer, **gen_kwargs)
    if use_cuda:
        torch.cuda.synchronize()
    t1 = time.perf_counter()
    energy1 = sampler.energy_mj() if sampler else None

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
    }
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
                # On Windows the NVIDIA driver can back CUDA allocations with
                # shared system memory ("sysmem fallback") instead of raising
                # OOM. Reserved > dedicated VRAM is only possible in that case.
                "exceeds_dedicated_vram": peak_reserved > dedicated,
            }
        )
    if sampler is not None:
        window = sampler.window_stats(t0, t1, energy0, energy1)
        record.update(window)
        total_out = generated * condition["batch_size"]
        if window.get("gpu_energy_j") is not None and total_out > 0:
            record["gpu_energy_per_output_token_j"] = window["gpu_energy_j"] / total_out
    return record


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


def run(config: dict[str, Any], store: RunStore) -> dict[str, int]:
    """Execute (or resume) a performance run. Returns outcome counts."""
    protocol = {**DEFAULT_PROTOCOL, **config.get("protocol", {})}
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
    counts = {"success": 0, "oom": 0, "error": 0, "skipped_done": 0}
    telemetry_cfg = config.get("telemetry", {"enabled": True, "interval_ms": 100})
    load_index = 0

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

        max_ctx = max(t.condition["input_tokens"] + t.condition["output_tokens"] for t in remaining)
        max_batch = max(t.condition["batch_size"] for t in remaining)
        estimate = estimate_fit(
            spec,
            group.load_config.precision,
            group.load_config.quantization,
            max_ctx,
            max_batch,
            _available_vram_mib() if group.load_config.device == "gpu" else None,
        )
        store.log("info", "memory estimate", group=group.group_key, estimate=estimate.__dict__)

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
                    # Make the OOM durable for resume as a group-level outcome.
                    load_record["trial_key"] = stable_hash({"group": group.group_key, "load": "oom"})
                store.append_trial(load_record)
                counts["oom" if oom else "error"] += 1
                cuda_cleanup()
                continue
            store.append_trial({**load_record, "status": "success", **loaded.metadata})

            # Cold probe: the first generation after load, before any warm-up.
            reference = min(remaining, key=lambda t: (t.condition["input_tokens"], t.condition["batch_size"]))
            if protocol["cold_start_probe"]:
                _run_one(store, group, spec, loaded, sampler, reference, "cold_probe", seed, counts, count=False)
            for i in range(int(protocol["warmup_runs"])):
                _run_one(store, group, spec, loaded, sampler, reference, "warmup", seed + i, counts, count=False)

            consecutive_errors = 0
            for trial in remaining:
                outcome = _run_one(
                    store, group, spec, loaded, sampler, trial, "measured",
                    seed + trial.repetition, counts, count=True,
                )
                consecutive_errors = consecutive_errors + 1 if outcome == "error" else 0
                if outcome == "oom" and protocol["mode"] == "capacity":
                    store.log("info", "capacity: stopping group at first OOM", condition=trial.condition)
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
    count: bool,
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
    try:
        record.update(_measure(loaded, trial.condition, sampler, seed))
        record["status"] = "success"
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
    if count:
        counts[record["status"]] = counts.get(record["status"], 0) + 1
    status = record["status"]
    if kind == "measured":
        c = trial.condition
        msg = (
            f"{spec.key} {group.load_config.label} in={c['input_tokens']} out={c['output_tokens']} "
            f"bs={c['batch_size']} cache={c['use_cache']} rep={trial.repetition} -> {status}"
        )
        if status == "success":
            def fmt(key: str, spec_: str) -> str:
                value = record.get(key)
                return "n/a" if value is None else format(value, spec_)

            msg += (
                f" | TTFT {fmt('ttft_ms', '.1f')} ms | TPOT {fmt('tpot_ms', '.2f')} ms"
                f" | {fmt('e2e_output_tokens_per_s', '.1f')} tok/s"
            )
        log.info(msg)
    return status
