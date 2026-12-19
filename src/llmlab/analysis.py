"""Derived summaries and automatic validation for performance runs.

Everything here reads raw run files and writes only to ``derived/``.
Summaries can be deleted and rebuilt at any time.
"""

from __future__ import annotations

import csv
import io
import json
from collections import defaultdict
from typing import Any

from llmlab.experiments.perf import build_plan
from llmlab.stats import bootstrap_ci, describe
from llmlab.tracking import COMPLETED_STATUSES, RunStore

CONDITION_KEYS = ("model", "load_config", "input_tokens", "output_tokens", "batch_size", "use_cache")

METRICS = (
    "ttft_ms",
    "tpot_ms",
    "decode_ms",
    "e2e_ms",
    "prefill_tokens_per_s",
    "decode_tokens_per_s",
    "e2e_output_tokens_per_s",
    "peak_allocated_mib",
    "peak_reserved_mib",
    "peak_additional_mib",
    "gpu_power_mean_w",
    "gpu_temp_max_c",
    "gpu_util_mean_pct",
    "gpu_graphics_clock_mean_mhz",
    "cpu_util_mean_pct",
    "process_rss_max_mib",
    "gpu_energy_per_output_token_j",
    "request_latency_ms",
    "per_sequence_output_tokens_per_s",
    "spill_direct_mib",
    "win_proc_shared_max_mib",
)


def _condition_id(condition: dict[str, Any]) -> tuple:
    return tuple(condition[k] for k in CONDITION_KEYS)


def dedicated_vram_mib(store: RunStore) -> float | None:
    """Dedicated VRAM of GPU 0 from the run manifest (None if unknown)."""
    gpus = store.manifest().get("environment", {}).get("hardware", {}).get("gpus") or []
    return gpus[0].get("total_memory_mib") if gpus else None


def exceeded_dedicated(record: dict[str, Any], dedicated_mib: float | None) -> bool | None:
    """Whether a trial's reserved memory exceeded dedicated VRAM.

    Uses the raw flag when present. For runs recorded before the flag existed,
    it is derived from ``peak_reserved_mib`` and the manifest's VRAM total.
    """
    if record.get("exceeds_dedicated_vram") is not None:
        return bool(record["exceeds_dedicated_vram"])
    reserved = record.get("peak_reserved_mib")
    if reserved is None or dedicated_mib is None:
        return None
    return reserved > dedicated_mib


def summarize_perf(store: RunStore) -> dict[str, Any]:
    """Aggregate measured trials per condition, with failure accounting."""
    records = store.trials()
    measured = [r for r in records if r.get("record_type") == "measured"]
    dedicated = dedicated_vram_mib(store)
    by_condition: dict[tuple, list[dict[str, Any]]] = defaultdict(list)
    for r in measured:
        by_condition[_condition_id(r["condition"])].append(r)

    rows: list[dict[str, Any]] = []
    for cid, group in sorted(by_condition.items(), key=lambda kv: tuple(map(str, kv[0]))):
        ok = [r for r in group if r["status"] == "success"]
        row: dict[str, Any] = dict(zip(CONDITION_KEYS, cid))
        row.update(
            n_success=len(ok),
            n_oom=sum(r["status"] == "oom" for r in group),
            n_error=sum(r["status"] == "error" for r in group),
            n_timeout=sum(r["status"] == "timeout" for r in group),
            n_skipped_preflight=sum(r["status"] == "skipped_preflight" for r in group),
            n_exceeds_dedicated_vram=sum(bool(exceeded_dedicated(r, dedicated)) for r in ok),
            n_spill_direct=sum(bool(r.get("spill_detected_direct")) for r in ok),
            n_spill_measured=sum(r.get("spill_detected_direct") is not None for r in ok),
            n_output_length_mismatch=sum(r.get("output_length_ok") is False for r in ok),
        )
        for metric in METRICS:
            stats = describe([r.get(metric) for r in ok])
            for name, value in stats.items():
                if name != "n":
                    row[f"{metric}__{name}"] = value
        itl = [v for r in ok for v in r.get("itl_ms", [])]
        itl_stats = describe(itl)
        for name in ("n", "p50", "p90", "p95", "max"):
            row[f"itl_pooled_ms__{name}"] = itl_stats[name]
        boot = bootstrap_ci([r.get("e2e_output_tokens_per_s") for r in ok])
        row["e2e_output_tokens_per_s__boot95"] = list(boot) if boot else None
        reasons = sorted({x for r in ok for x in (r.get("gpu_throttle_reasons") or [])})
        row["throttle_reasons_seen"] = reasons
        rows.append(row)

    loads = [r for r in records if r.get("record_type") == "load"]
    cold = [r for r in records if r.get("record_type") == "cold_probe" and r["status"] == "success"]
    warm = [r for r in records if r.get("record_type") == "warmup" and r["status"] == "success"]
    return {
        "run_id": store.manifest()["run_id"],
        "conditions": rows,
        "loads": [
            {
                k: r.get(k)
                for k in (
                    "model", "load_config", "status", "phase", "load_index_in_process", "load_time_s",
                    "model_allocated_mib", "footprint_mib", "attn_implementation_actual",
                    "param_dtype_actual", "error",
                )
            }
            for r in loads
        ],
        "cold_vs_warm": [
            {
                "model": c["model"],
                "load_config": c["load_config"],
                "cold_ttft_ms": c.get("ttft_ms"),
                "cold_e2e_ms": c.get("e2e_ms"),
                "warmup_ttft_ms": [w.get("ttft_ms") for w in warm if w["group_key"] == c["group_key"]],
                "condition": c["condition"],
            }
            for c in cold
        ],
        "capacity": _capacity(rows),
        "dedicated_vram_mib": dedicated,
        "notes": [
            "Pooled ITL percentiles pool tokens across repetitions; tokens are not independent.",
            "p90/p95/CI fields are null where the sample size gate is not met (see llmlab.stats).",
            "n_exceeds_dedicated_vram > 0 means the Windows driver backed CUDA memory with "
            "shared system RAM (sysmem fallback); latency in those trials is not comparable. "
            "This is an inferred spill signal and misses partial spill.",
            "n_spill_direct counts trials whose Windows 'GPU Process Memory\\Shared Usage' rose by "
            "more than protocol.spill_threshold_mib during the trial (direct measurement); "
            "n_spill_measured is the number of trials where that counter was readable.",
        ],
    }


def _capacity(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Largest input length per (model, load_config, batch) under two definitions.

    * within_dedicated_vram: every repetition succeeded without exceeding VRAM.
    * any_success: at least one success, including sysmem-fallback trials.
    """
    out: dict[tuple, dict[str, Any]] = {}
    for row in rows:
        key = (row["model"], row["load_config"], row["batch_size"], row["output_tokens"])
        entry = out.setdefault(
            key,
            {
                "model": key[0], "load_config": key[1], "batch_size": key[2], "output_tokens": key[3],
                "max_input_within_dedicated_vram": None, "max_input_any_success": None,
                "min_input_oom": None,
            },
        )
        n_in = row["input_tokens"]
        if row["n_success"] > 0:
            entry["max_input_any_success"] = max(entry["max_input_any_success"] or 0, n_in)
            clean = (
                row["n_exceeds_dedicated_vram"] == 0 and row.get("n_spill_direct", 0) == 0
                and row["n_oom"] == 0 and row["n_error"] == 0 and row.get("n_timeout", 0) == 0
            )
            if clean:
                entry["max_input_within_dedicated_vram"] = max(
                    entry["max_input_within_dedicated_vram"] or 0, n_in
                )
        if row["n_oom"] > 0:
            current = entry["min_input_oom"]
            entry["min_input_oom"] = n_in if current is None else min(current, n_in)
    return list(out.values())


def validate_perf(store: RunStore) -> dict[str, Any]:
    """Check run integrity: completeness, duplicates and physical plausibility."""
    config = store.manifest()["config"]
    plan = build_plan(config)
    planned = {t.trial_key: t for g in plan for t in g.trials}
    records = store.trials()
    measured = [r for r in records if r.get("record_type") == "measured"]
    issues: list[str] = []

    seen: dict[str, int] = defaultdict(int)
    for r in measured:
        seen[r["trial_key"]] += 1
        if r["trial_key"] not in planned:
            issues.append(f"record {r['trial_key']} not in plan")
    duplicates = [k for k, n in seen.items() if n > 1]
    completed = {r["trial_key"] for r in measured if r["status"] in COMPLETED_STATUSES}
    not_planned_to_run: set[str] = set()
    if config.get("protocol", {}).get("mode") == "capacity":
        # Capacity mode stops a group at its first OOM by design. Trials that
        # come after that point in the ascending plan are not missing data.
        stops = ("oom", "timeout")
        oom_groups = {r["group_key"] for r in measured if r["status"] in stops}
        for group in plan:
            if group.group_key not in oom_groups:
                continue
            stop = next(
                i for i, t in enumerate(group.trials)
                if any(r["trial_key"] == t.trial_key and r["status"] in stops for r in measured)
            )
            not_planned_to_run.update(t.trial_key for t in group.trials[stop + 1:])
    missing = sorted(set(planned) - completed - not_planned_to_run)

    for r in measured:
        if r["status"] != "success":
            continue
        key = r["trial_key"]
        if r.get("output_length_ok") is False:
            issues.append(f"{key}: generated length != requested")
        ttft, e2e, tpot = r.get("ttft_ms"), r.get("e2e_ms"), r.get("tpot_ms")
        if ttft is None or ttft <= 0:
            issues.append(f"{key}: non-positive TTFT")
        if e2e is not None and ttft is not None and ttft > e2e:
            issues.append(f"{key}: TTFT exceeds E2E")
        if tpot is not None and tpot <= 0:
            issues.append(f"{key}: non-positive TPOT")
        expected_itl = r.get("output_tokens_per_sequence", 0) - 1
        if expected_itl > 0 and len(r.get("itl_ms", [])) != expected_itl:
            issues.append(f"{key}: ITL count mismatch")

    load_failures = [r for r in records if r.get("record_type") == "load" and r["status"] != "success"]
    return {
        "planned_trials": len(planned),
        "measured_records": len(measured),
        "completed_trials": len(completed),
        "missing_trials": len(missing),
        "missing_trial_keys": missing[:50],
        "not_run_after_capacity_oom": len(not_planned_to_run),
        "duplicate_trial_keys": duplicates,
        "load_failures": len(load_failures),
        "issues": issues,
        "valid": not issues and not duplicates,
        "complete": not missing,
        "raw_checksums": store.raw_checksums(),
    }


def rows_to_csv(rows: list[dict[str, Any]]) -> str:
    """Serialise summary rows (union of keys, stable order)."""
    if not rows:
        return ""
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=fields)
    writer.writeheader()
    for row in rows:
        writer.writerow({k: json.dumps(v) if isinstance(v, (list, dict)) else v for k, v in row.items()})
    return buffer.getvalue()


def write_perf_artifacts(store: RunStore) -> dict[str, Any]:
    """Build and write derived summary + validation files. Returns validation."""
    summary = summarize_perf(store)
    validation = validate_perf(store)
    store.write_derived("summary.json", json.dumps(summary, indent=2, default=str))
    store.write_derived("summary.csv", rows_to_csv(summary["conditions"]))
    store.write_derived("validation.json", json.dumps(validation, indent=2, default=str))
    return validation
