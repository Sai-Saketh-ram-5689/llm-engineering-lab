"""Phase 2C capacity criteria (pre-registered: docs/protocols/phase2c_oversubscription.md §4-5).

Usage::

    uv run python -m llmlab.confirmatory.capacity RUN_DIR
"""

from __future__ import annotations

import json
import math
import statistics
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

TTFT_PRACTICAL_MS = 10_000.0
TPOT_FACTOR = 2.0
REPS = 3
SPILL_FIT_MIN_L = 1024


def _rows(run_dir: Path) -> list[dict[str, Any]]:
    out = []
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


def group_capacity(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Apply the §4 criteria to the measured records of one group."""
    by_len: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for r in records:
        by_len[r["condition"]["input_tokens"]].append(r)
    lengths = sorted(by_len)
    per_len = []
    for L in lengths:
        rs = by_len[L]
        ok = [r for r in rs if r["status"] == "success"]
        ttft = [r["ttft_ms"] for r in ok if r.get("ttft_ms") is not None]
        tpot = [r["tpot_ms"] for r in ok if r.get("tpot_ms") is not None]
        per_len.append({
            "L": L,
            "n": len(rs),
            "n_success": len(ok),
            "statuses": sorted({r["status"] for r in rs}),
            "direct_spill_any": any(r.get("spill_detected_direct") for r in ok),
            "direct_spill_measured": any(r.get("spill_detected_direct") is not None for r in ok),
            "max_spill_direct_mib": max((r.get("spill_direct_mib") or 0.0) for r in ok) if ok else None,
            "inferred_spill_any": any(r.get("exceeds_dedicated_vram") for r in ok),
            "median_ttft_ms": statistics.median(ttft) if ttft else None,
            "median_tpot_ms": statistics.median(tpot) if tpot else None,
            "max_peak_reserved_mib": max((r.get("peak_reserved_mib") or 0.0) for r in ok) if ok else None,
        })
    base_tpot = next((p["median_tpot_ms"] for p in per_len if p["L"] == min(lengths) and p["median_tpot_ms"]), None)

    def practical(p: dict[str, Any]) -> bool:
        return (
            p["n_success"] == REPS and p["n"] == REPS
            and not p["direct_spill_any"] and not p["inferred_spill_any"]
            and p["median_ttft_ms"] is not None and p["median_ttft_ms"] <= TTFT_PRACTICAL_MS
            and base_tpot is not None and p["median_tpot_ms"] is not None
            and p["median_tpot_ms"] <= TPOT_FACTOR * base_tpot
        )

    # Registered definition (phase2c §4): L is practical only if it AND every smaller L meet all criteria.
    # Every length is evaluated (``meets_criteria``); ``practical`` is the prefix rule. Evaluating all lengths
    # keeps the schema complete: an earlier version stopped at the first failure, so longer lengths had no
    # ``practical`` field and the report raised KeyError (2026-12-22).
    max_practical = None
    prefix_ok = True
    for p in per_len:
        p["meets_criteria"] = practical(p)
        prefix_ok = prefix_ok and p["meets_criteria"]
        p["practical"] = prefix_ok
        if prefix_ok:
            max_practical = p["L"]
    successes = [p["L"] for p in per_len if p["n_success"] > 0]
    direct = [p["L"] for p in per_len if p["direct_spill_any"]]
    inferred = [p["L"] for p in per_len if p["inferred_spill_any"]]

    degradation = None
    clean = [p for p in per_len if p["L"] >= SPILL_FIT_MIN_L and not p["direct_spill_any"]
             and not p["inferred_spill_any"] and p["median_ttft_ms"]]
    first_spill = next((p for p in per_len if (p["direct_spill_any"] or p["inferred_spill_any"]) and p["median_ttft_ms"]), None)
    if first_spill and len(clean) >= 2:
        x = np.log([p["L"] for p in clean])
        y = np.log([p["median_ttft_ms"] for p in clean])
        slope, intercept = np.polyfit(x, y, 1)
        predicted = math.exp(intercept + slope * math.log(first_spill["L"]))
        degradation = {
            "first_spill_L": first_spill["L"],
            "observed_ttft_ms": first_spill["median_ttft_ms"],
            "predicted_ttft_ms_no_spill": predicted,
            "ttft_ratio": first_spill["median_ttft_ms"] / predicted,
            "fit_exponent": float(slope),
            "fit_points": [p["L"] for p in clean],
            "tpot_ratio_vs_L_min": (first_spill["median_tpot_ms"] / base_tpot)
            if first_spill["median_tpot_ms"] and base_tpot else None,
        }
    return {
        "per_length": per_len,
        "max_successful_context": max(successes) if successes else None,
        "max_practical_context": max_practical,
        "direct_oversubscription_threshold": min(direct) if direct else None,
        "inferred_oversubscription_threshold": min(inferred) if inferred else None,
        "direct_spill_measurable": any(p["direct_spill_measured"] for p in per_len),
        "first_failure": next(({"L": p["L"], "statuses": p["statuses"]} for p in per_len
                               if p["n_success"] < p["n"]), None),
        "latency_degradation": degradation,
    }


def check_prediction(groups: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    """Evaluate H-C1 statements for every group, by attention path."""
    out = []
    for label, cap in groups.items():
        path = "cudnn" if label.endswith("-cudnn") else "default"
        if path == "cudnn":
            out.append({"group": label, "statement": "max practical context == 8192",
                        "observed": cap["max_practical_context"], "holds": cap["max_practical_context"] == 8192})
            out.append({"group": label, "statement": "no direct spill at any length",
                        "observed": cap["direct_oversubscription_threshold"],
                        "holds": cap["direct_spill_measurable"] and cap["direct_oversubscription_threshold"] is None})
        else:
            thr = cap["direct_oversubscription_threshold"]
            out.append({"group": label, "statement": "direct oversubscription threshold <= 6144",
                        "observed": thr, "holds": thr is not None and thr <= 6144})
            mp = cap["max_practical_context"]
            out.append({"group": label, "statement": "max practical context <= 5120",
                        "observed": mp, "holds": mp is not None and mp <= 5120})
    return out


def analyse_run(run_dir: Path) -> dict[str, Any]:
    rows = _rows(run_dir)
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        grouped[f"{r['model']}|{r['load_config']}"].append(r)
    groups = {k: group_capacity(v) for k, v in sorted(grouped.items())}
    prediction = check_prediction(groups)
    return {"run": run_dir.name, "groups": groups, "H-C1": prediction,
            "H-C1_holds": bool(prediction) and all(p["holds"] for p in prediction)}


def report_markdown(result: dict[str, Any]) -> str:
    lines = [f"# Phase 2C capacity results: `{result['run']}`", "",
             "| Group | max successful | max practical | direct spill from | inferred spill from | first failure | TTFT ratio at first spill |",
             "|---|---|---|---|---|---|---|"]
    for label, g in result["groups"].items():
        deg = g["latency_degradation"]
        lines.append(f"| {label} | {g['max_successful_context']} | {g['max_practical_context']} | "
                     f"{g['direct_oversubscription_threshold']} | {g['inferred_oversubscription_threshold']} | "
                     f"{g['first_failure']} | {deg['ttft_ratio']:.2f}x at L={deg['first_spill_L']} |" if deg else
                     f"| {label} | {g['max_successful_context']} | {g['max_practical_context']} | "
                     f"{g['direct_oversubscription_threshold']} | {g['inferred_oversubscription_threshold']} | "
                     f"{g['first_failure']} | n/a |")
    lines += ["", "## Per length", "", "| Group | L | success | spill MiB (direct) | inferred spill | median TTFT ms | median TPOT ms | peak reserved MiB | practical |",
              "|---|---|---|---|---|---|---|---|---|"]
    for label, g in result["groups"].items():
        for p in g["per_length"]:
            def f(v, spec=".1f"):
                return "n/a" if v is None else format(v, spec)
            lines.append(f"| {label} | {p['L']} | {p['n_success']}/{p['n']} | {f(p['max_spill_direct_mib'])} | "
                         f"{p['inferred_spill_any']} | {f(p['median_ttft_ms'], '.0f')} | {f(p['median_tpot_ms'])} | "
                         f"{f(p['max_peak_reserved_mib'], '.0f')} | {p['practical']} |")
    lines += ["", f"## H-C1: {'holds' if result['H-C1_holds'] else 'does not hold'}", ""]
    for p in result["H-C1"]:
        lines.append(f"- {p['group']}: {p['statement']}: observed {p['observed']} -> {'holds' if p['holds'] else 'fails'}")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    args = argv if argv is not None else sys.argv[1:]
    run_dir = Path(args[0])
    result = analyse_run(run_dir)
    (run_dir / "derived").mkdir(exist_ok=True)
    (run_dir / "derived" / "capacity_2c.json").write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")
    text = report_markdown(result)
    (run_dir / "derived" / "capacity_2c.md").write_text(text, encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
