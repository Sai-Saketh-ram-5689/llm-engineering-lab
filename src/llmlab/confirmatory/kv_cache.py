"""Phase 2E paired KV-cache analysis (pre-registered: docs/protocols/phase2e_kv_cache.md).

Usage::

    uv run python -m llmlab.confirmatory.kv_cache RUN_DIR [RUN_DIR ...]
"""

from __future__ import annotations

import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from llmlab.stats import holm_bonferroni, paired_permutation_test

ALPHA = 0.05
N_BOOT = 10000
BOOT_SEED = 20261219
PRIMARY = "e2e_ms"
SECONDARY = ("ttft_ms", "tpot_ms", "peak_allocated_mib", "peak_additional_mib", "gpu_energy_per_output_token_j")


def load_measured(run_dirs: list[Path]) -> list[dict[str, Any]]:
    from llmlab.quarantine import assert_usable

    out = []
    for run_dir in run_dirs:
        assert_usable(run_dir, "confirmatory analysis")
        with (run_dir / "trials.jsonl").open(encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if r.get("record_type") == "measured":
                    out.append(r)
    return out


def _cell_key(r: dict[str, Any]) -> tuple:
    c = r["condition"]
    return (r["model"], r["load_config"], c["input_tokens"], c["output_tokens"], c["batch_size"])


def make_pairs(records: list[dict[str, Any]]) -> tuple[dict[tuple, list[tuple[dict, dict]]], list[dict]]:
    """Pair cache-on and cache-off trials by cell and repetition.

    A pair is usable only if both trials succeeded with the requested
    length and no spill. Unusable pairs are returned with a reason.
    """
    slots: dict[tuple, dict[bool, dict]] = defaultdict(dict)
    for r in records:
        slots[(*_cell_key(r), r["repetition"])][bool(r["condition"]["use_cache"])] = r
    pairs: dict[tuple, list[tuple[dict, dict]]] = defaultdict(list)
    dropped = []
    for key, sides in sorted(slots.items(), key=lambda kv: tuple(map(str, kv[0]))):
        on, off = sides.get(True), sides.get(False)
        reason = None
        if on is None or off is None:
            reason = "partner missing"
        else:
            for r in (on, off):
                if r["status"] != "success":
                    reason = f"status={r['status']} (cache={r['condition']['use_cache']})"
                elif r.get("output_length_ok") is False:
                    reason = "generated length != requested"
                elif r.get("spill_detected_direct") or r.get("exceeds_dedicated_vram"):
                    reason = "sysmem spill"
        if reason:
            dropped.append({"cell": key[:-1], "repetition": key[-1], "reason": reason})
        else:
            pairs[key[:-1]].append((on, off))
    return pairs, dropped


def _geo_ratio_ci(on: np.ndarray, off: np.ndarray, level: float = 0.95) -> tuple[float, float, float]:
    logs = np.log(on) - np.log(off)
    rng = np.random.default_rng(BOOT_SEED)
    boots = logs[rng.integers(0, len(logs), (N_BOOT, len(logs)))].mean(axis=1)
    tail = (1 - level) / 2
    return float(np.exp(logs.mean())), float(np.exp(np.quantile(boots, tail))), float(np.exp(np.quantile(boots, 1 - tail)))


def analyse(records: list[dict[str, Any]]) -> dict[str, Any]:
    pairs, dropped = make_pairs(records)
    cells = []
    for key, ps in pairs.items():
        on = np.array([p[0][PRIMARY] for p in ps], float)
        off = np.array([p[1][PRIMARY] for p in ps], float)
        cell: dict[str, Any] = {
            "model": key[0], "load_config": key[1], "input_tokens": key[2], "output_tokens": key[3],
            "batch_size": key[4], "n_pairs": len(ps),
            "median_e2e_cache_ms": float(np.median(on)), "median_e2e_nocache_ms": float(np.median(off)),
        }
        if len(ps) >= 2:
            ratio, lo, hi = _geo_ratio_ci(on, off)
            test = paired_permutation_test(np.log(on), np.log(off))
            cell.update(geo_mean_ratio_cache_over_nocache=ratio, ci95=[lo, hi], p_value=test["p_value"],
                        cohens_dz_log=test["cohens_dz"],
                        n_pairs_cache_faster=int((on < off).sum()))
        for metric in SECONDARY:
            a = [p[0].get(metric) for p in ps if p[0].get(metric) is not None and p[1].get(metric) is not None]
            b = [p[1].get(metric) for p in ps if p[0].get(metric) is not None and p[1].get(metric) is not None]
            if a:
                cell[f"{metric}__median_cache"] = float(np.median(a))
                cell[f"{metric}__median_nocache"] = float(np.median(b))
        cells.append(cell)
    # Holm within each model/configuration family (8 cells each).
    families: dict[tuple, list[dict[str, Any]]] = defaultdict(list)
    for c in cells:
        if "p_value" in c:
            families[(c["model"], c["load_config"])].append(c)
    for tested in families.values():
        for c, p_adj in zip(tested, holm_bonferroni([c["p_value"] for c in tested])):
            c["p_holm"] = p_adj
            c["holm_family_size"] = len(tested)
            if p_adj < ALPHA:
                c["decision"] = "cache faster" if c["geo_mean_ratio_cache_over_nocache"] < 1 else "cache slower"
            else:
                c["decision"] = "no difference detected"
    return {"protocol": "docs/protocols/phase2e_kv_cache.md", "cells": cells, "dropped_pairs": dropped,
            "n_records": len(records), "n_pairs": sum(c["n_pairs"] for c in cells)}


def report_markdown(result: dict[str, Any]) -> str:
    lines = ["# Phase 2E KV-cache paired results", "",
             f"Records {result['n_records']}, usable pairs {result['n_pairs']}, dropped pairs {len(result['dropped_pairs'])}.",
             "", "| Model | Config | in | out | B | pairs | median E2E cache / no-cache ms | geo-mean ratio [95% CI] | cache faster | Holm p | decision |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for c in result["cells"]:
        ratio = (f"{c['geo_mean_ratio_cache_over_nocache']:.3f} [{c['ci95'][0]:.3f}, {c['ci95'][1]:.3f}]"
                 if "ci95" in c else "n/a")
        lines.append(f"| {c['model']} | {c['load_config']} | {c['input_tokens']} | {c['output_tokens']} | {c['batch_size']} | "
                     f"{c['n_pairs']} | {c['median_e2e_cache_ms']:.0f} / {c['median_e2e_nocache_ms']:.0f} | {ratio} | "
                     f"{c.get('n_pairs_cache_faster', 'n/a')}/{c['n_pairs']} | {c.get('p_holm', float('nan')):.4f} | {c.get('decision', 'not tested')} |")
    if result["dropped_pairs"]:
        lines += ["", "## Dropped pairs", ""] + [f"- {d['cell']} rep {d['repetition']}: {d['reason']}" for d in result["dropped_pairs"]]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    args = argv if argv is not None else sys.argv[1:]
    runs = [Path(a) for a in args]
    result = analyse(load_measured(runs))
    result["runs"] = [r.name for r in runs]
    out = runs[0] / "derived"
    out.mkdir(exist_ok=True)
    (out / "kv_cache_2e.json").write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")
    text = report_markdown(result)
    (out / "kv_cache_2e.md").write_text(text, encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
