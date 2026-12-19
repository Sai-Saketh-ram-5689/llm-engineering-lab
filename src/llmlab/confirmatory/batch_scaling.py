"""Phase 2B confirmatory batch-scaling analysis (pre-registered).

Protocol: docs/protocols/phase2b_batch_scaling.md. The constants below are
part of the pre-registration.

Usage::

    uv run python -m llmlab.confirmatory.batch_scaling            # all sessions found
    uv run python -m llmlab.confirmatory.batch_scaling --out DIR  # output location
"""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np

from llmlab.paths import RESULTS_DIR, RUNS_DIR

# ------------------------------------------------------------ pre-registration
RUN_NAME_PREFIX = "confirm_batch_scaling_s"
SESSIONS_REQUIRED = 3
REPS_PER_SESSION = 10
BATCH_SIZES = (1, 2, 4, 8, 16, 32)
B_LOW, B_HIGH = 1, 32
CONFIGS = (
    ("qwen2.5-0.5b-instruct", "gpu-fp16-none-sdpa"),
    ("qwen2.5-0.5b-instruct", "gpu-fp16-nf4-sdpa"),
    ("qwen2.5-1.5b-instruct", "gpu-fp16-nf4-sdpa"),
)
N_PRIMARY_TESTS = 9  # 3 hypotheses x 3 configurations
FAMILY_ALPHA = 0.05
CI_LEVEL_PRIMARY = 1 - FAMILY_ALPHA / N_PRIMARY_TESTS  # Bonferroni, two-sided
CI_LEVEL_SECONDARY = 0.95
N_BOOT = 20000
BOOT_SEED = 20261219


@dataclass(frozen=True)
class Hypothesis:
    """A threshold hypothesis on the ratio mean(metric @ B_HIGH) / mean(metric @ B_LOW)."""

    hid: str
    metric: str
    direction: str  # "greater": lower CI bound > threshold; "less": upper bound < threshold
    threshold: float
    statement: str


HYPOTHESES = (
    Hypothesis(
        "H-B1", "decode_tokens_per_s", "greater", 16.0,
        "Aggregate decode throughput at B=32 is more than 16x that at B=1.",
    ),
    Hypothesis(
        "H-B2", "tpot_ms", "less", 1.25,
        "Per-sequence time per output token at B=32 is less than 1.25x that at B=1.",
    ),
    Hypothesis(
        "H-B3", "gpu_energy_per_output_token_j", "less", 0.25,
        "GPU energy per output token at B=32 is less than 0.25x that at B=1.",
    ),
)

SECONDARY_METRICS = (
    "decode_tokens_per_s",
    "e2e_output_tokens_per_s",
    "per_sequence_output_tokens_per_s",
    "tpot_ms",
    "ttft_ms",
    "request_latency_ms",
    "gpu_energy_per_output_token_j",
    "peak_allocated_mib",
    "peak_reserved_mib",
    "gpu_util_mean_pct",
    "cpu_util_mean_pct",
    "gpu_temp_max_c",
    "gpu_graphics_clock_mean_mhz",
    "gpu_power_mean_w",
)
THERMAL_REASONS = {"hw_thermal_slowdown", "sw_thermal_slowdown", "hw_slowdown"}


# ------------------------------------------------------------------ data
def run_name(manifest: dict[str, Any]) -> str:
    """Experiment name of a run. The runner stores it under ``config.name`` (deviation D1)."""
    return manifest.get("name") or (manifest.get("config") or {}).get("name", "")


def find_session_runs(runs_dir: Path = RUNS_DIR) -> list[Path]:
    """Run directories whose manifest name starts with the pre-registered prefix."""
    out = []
    for manifest in sorted(runs_dir.glob("*/manifest.json")):
        name = run_name(json.loads(manifest.read_text(encoding="utf-8")))
        if name.startswith(RUN_NAME_PREFIX):
            out.append(manifest.parent)
    return out


def load_trials(run_dirs: Sequence[Path]) -> list[dict[str, Any]]:
    """Tidy measured-trial rows from session runs (all statuses kept)."""
    rows = []
    for run_dir in run_dirs:
        manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
        session = run_name(manifest)[len(RUN_NAME_PREFIX):]
        with (run_dir / "trials.jsonl").open(encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if r.get("record_type") != "measured":
                    continue
                row = {
                    "session": session,
                    "run_id": manifest["run_id"],
                    "model": r["model"],
                    "load_config": r["load_config"],
                    "batch_size": r["condition"]["batch_size"],
                    "repetition": r.get("repetition"),
                    "status": r["status"],
                    "output_length_ok": r.get("output_length_ok"),
                    "spill_detected_direct": r.get("spill_detected_direct"),
                    "exceeds_dedicated_vram": r.get("exceeds_dedicated_vram"),
                    "throttle_reasons": r.get("gpu_throttle_reasons") or [],
                }
                for metric in SECONDARY_METRICS:
                    row[metric] = r.get(metric)
                rows.append(row)
    return rows


def apply_exclusions(rows: list[dict[str, Any]]) -> tuple[list[dict], list[dict]]:
    """Pre-registered exclusions. Returns (included, excluded with reason)."""
    included, excluded = [], []
    for row in rows:
        reason = None
        if row["status"] != "success":
            reason = f"status={row['status']}"
        elif row["output_length_ok"] is False:
            reason = "generated length != requested"
        elif row["spill_detected_direct"]:
            reason = "direct sysmem spill"
        elif row["exceeds_dedicated_vram"]:
            reason = "inferred sysmem spill (reserved > dedicated)"
        if reason:
            excluded.append({**row, "exclusion_reason": reason})
        else:
            included.append(row)
    return included, excluded


# ------------------------------------------------------------------ statistics
def stratified_ratio_bootstrap(
    high: dict[str, list[float]],
    low: dict[str, list[float]],
    level: float,
    n_boot: int = N_BOOT,
    seed: int = BOOT_SEED,
) -> tuple[float, float, float]:
    """Ratio of pooled means with a session-stratified percentile bootstrap.

    Observations are resampled with replacement within each session
    separately, which keeps the session structure of the design.
    """
    sessions = sorted(set(high) & set(low))
    if not sessions:
        raise ValueError("no common sessions")
    rng = np.random.default_rng(seed)
    hi = [np.asarray(high[s], float) for s in sessions]
    lo = [np.asarray(low[s], float) for s in sessions]
    point = float(np.concatenate(hi).mean() / np.concatenate(lo).mean())
    def pooled_means(groups: list[np.ndarray]) -> np.ndarray:
        total = np.zeros(n_boot)
        for x in groups:
            total += x[rng.integers(0, len(x), (n_boot, len(x)))].sum(axis=1)
        return total / sum(len(x) for x in groups)

    ratios = pooled_means(hi) / pooled_means(lo)
    tail = (1 - level) / 2
    return point, float(np.quantile(ratios, tail)), float(np.quantile(ratios, 1 - tail))


def hedges_g(a: Sequence[float], b: Sequence[float]) -> float | None:
    """Bias-corrected standardized mean difference (a - b)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    na, nb = len(a), len(b)
    if na < 2 or nb < 2:
        return None
    pooled = math.sqrt(((na - 1) * a.var(ddof=1) + (nb - 1) * b.var(ddof=1)) / (na + nb - 2))
    if pooled == 0:
        return None
    correction = 1 - 3 / (4 * (na + nb) - 9)
    return float((a.mean() - b.mean()) / pooled * correction)


def decide(h: Hypothesis, lo: float, hi: float, session_points: list[float]) -> str:
    """Pre-registered decision rule."""
    if h.direction == "greater":
        ci_pass, ci_fail = lo > h.threshold, hi < h.threshold
        sessions_pass = all(p > h.threshold for p in session_points)
    else:
        ci_pass, ci_fail = hi < h.threshold, lo > h.threshold
        sessions_pass = all(p < h.threshold for p in session_points)
    if ci_pass and sessions_pass:
        return "supported"
    if ci_pass:
        return "inconclusive (session inconsistency)"
    if ci_fail:
        return "not supported"
    return "inconclusive (CI contains threshold)"


def _by_session(rows: list[dict], model: str, cfg: str, batch: int, metric: str) -> dict[str, list[float]]:
    out: dict[str, list[float]] = defaultdict(list)
    for r in rows:
        if r["model"] == model and r["load_config"] == cfg and r["batch_size"] == batch:
            if r.get(metric) is not None:
                out[r["session"]].append(float(r[metric]))
    return dict(out)


def mean_ci(values: Sequence[float], level: float = CI_LEVEL_SECONDARY, seed: int = BOOT_SEED) -> dict[str, Any]:
    """Mean with a percentile bootstrap CI (n >= 10) for descriptive tables."""
    v = np.asarray([x for x in values if x is not None], float)
    if len(v) == 0:
        return {"n": 0, "mean": None, "lo": None, "hi": None, "sd": None}
    res: dict[str, Any] = {"n": int(len(v)), "mean": float(v.mean()), "sd": float(v.std(ddof=1)) if len(v) > 1 else None}
    if len(v) >= 10:
        rng = np.random.default_rng(seed)
        boots = v[rng.integers(0, len(v), (5000, len(v)))].mean(axis=1)
        tail = (1 - level) / 2
        res.update(lo=float(np.quantile(boots, tail)), hi=float(np.quantile(boots, 1 - tail)))
    else:
        res.update(lo=None, hi=None)
    return res


def analyse(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Run the full pre-registered analysis on tidy rows."""
    included, excluded = apply_exclusions(rows)
    sessions = sorted({r["session"] for r in rows})
    primary = []
    for h in HYPOTHESES:
        for model, cfg in CONFIGS:
            high = _by_session(included, model, cfg, B_HIGH, h.metric)
            low = _by_session(included, model, cfg, B_LOW, h.metric)
            entry: dict[str, Any] = {
                "hypothesis": h.hid, "metric": h.metric, "model": model, "load_config": cfg,
                "threshold": h.threshold, "direction": h.direction,
                "n_high": sum(map(len, high.values())), "n_low": sum(map(len, low.values())),
            }
            if not high or not low:
                entry.update(decision="not tested (no data)")
                primary.append(entry)
                continue
            point, lo, hi = stratified_ratio_bootstrap(high, low, CI_LEVEL_PRIMARY)
            session_points = [
                float(np.mean(high[s]) / np.mean(low[s])) for s in sorted(set(high) & set(low))
            ]
            entry.update(
                ratio=point, ci_level=CI_LEVEL_PRIMARY, ci_lo=lo, ci_hi=hi,
                session_ratios=session_points,
                hedges_g=hedges_g(sum(high.values(), []), sum(low.values(), [])),
                decision=decide(h, lo, hi, session_points),
            )
            if len(session_points) < SESSIONS_REQUIRED:
                entry["decision"] += f" [only {len(session_points)} of {SESSIONS_REQUIRED} sessions]"
            primary.append(entry)

    # Thermal sensitivity: repeat primary ratios without thermally limited trials.
    cool = [r for r in included if not (set(r["throttle_reasons"]) & THERMAL_REASONS)]
    sensitivity = []
    for h in HYPOTHESES:
        for model, cfg in CONFIGS:
            high = _by_session(cool, model, cfg, B_HIGH, h.metric)
            low = _by_session(cool, model, cfg, B_LOW, h.metric)
            if high and low and all(len(v) >= 2 for v in (*high.values(), *low.values())):
                point, lo, hi = stratified_ratio_bootstrap(high, low, CI_LEVEL_PRIMARY)
                sensitivity.append({"hypothesis": h.hid, "model": model, "load_config": cfg,
                                    "ratio": point, "ci_lo": lo, "ci_hi": hi,
                                    "n_high": sum(map(len, high.values())), "n_low": sum(map(len, low.values()))})

    curves = []
    for model, cfg in CONFIGS:
        for b in BATCH_SIZES:
            cell = [r for r in included if r["model"] == model and r["load_config"] == cfg and r["batch_size"] == b]
            row: dict[str, Any] = {"model": model, "load_config": cfg, "batch_size": b, "n": len(cell)}
            for metric in SECONDARY_METRICS:
                stats = mean_ci([r[metric] for r in cell])
                row[metric] = stats
            row["n_thermal_limited"] = sum(bool(set(r["throttle_reasons"]) & THERMAL_REASONS) for r in cell)
            curves.append(row)

    # Secondary (descriptive, not multiplicity-controlled): TPOT growth per
    # doubling of batch, by configuration, from an OLS fit of log2 TPOT on log2 B.
    slopes = []
    for model, cfg in CONFIGS:
        pts = [(math.log2(r["batch_size"]), math.log2(r["tpot_ms"])) for r in included
               if r["model"] == model and r["load_config"] == cfg and r.get("tpot_ms")]
        if len(pts) >= 3:
            x, y = np.array(pts).T
            slope, intercept = np.polyfit(x, y, 1)
            slopes.append({"model": model, "load_config": cfg, "log2_tpot_per_log2_batch": float(slope),
                           "tpot_factor_per_doubling": float(2 ** slope), "n": len(pts)})

    return {
        "protocol": "docs/protocols/phase2b_batch_scaling.md",
        "sessions": sessions,
        "n_measured_records": len(rows),
        "n_included": len(included),
        "n_excluded": len(excluded),
        "exclusions": [{k: e[k] for k in ("session", "model", "load_config", "batch_size", "repetition",
                                           "status", "exclusion_reason")} for e in excluded],
        "primary": primary,
        "thermal_sensitivity": sensitivity,
        "curves": curves,
        "secondary_tpot_scaling": slopes,
    }


# ------------------------------------------------------------------ outputs
def _fmt(x: Any, spec: str = ".3g") -> str:
    return "n/a" if x is None else format(x, spec)


def report_markdown(result: dict[str, Any]) -> str:
    lines = [
        "# Phase 2B confirmatory batch scaling: results",
        "",
        f"Protocol: `{result['protocol']}`. Sessions: {', '.join(result['sessions']) or 'none'}. "
        f"Measured records: {result['n_measured_records']}; included {result['n_included']}; "
        f"excluded {result['n_excluded']}.",
        "",
        f"## Primary hypotheses ({CI_LEVEL_PRIMARY:.2%} session-stratified bootstrap CIs, Bonferroni over 9)",
        "",
        "| Hyp. | Config | Ratio B32/B1 | CI | Threshold | Session ratios | Hedges g | n (B32/B1) | Decision |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for p in result["primary"]:
        cfg = f"{p['model']} {p['load_config']}"
        if "ratio" not in p:
            lines.append(f"| {p['hypothesis']} | {cfg} | | | | | | | {p['decision']} |")
            continue
        sess = ", ".join(_fmt(s) for s in p["session_ratios"])
        op = ">" if p["direction"] == "greater" else "<"
        lines.append(
            f"| {p['hypothesis']} | {cfg} | {_fmt(p['ratio'])} | [{_fmt(p['ci_lo'])}, {_fmt(p['ci_hi'])}] | "
            f"{op} {p['threshold']} | {sess} | {_fmt(p['hedges_g'])} | {p['n_high']}/{p['n_low']} | {p['decision']} |"
        )
    lines += ["", "## Per-batch means (95% bootstrap CI)", ""]
    lines.append("| Config | B | n | decode tok/s (aggregate) | per-seq tok/s | TPOT ms | TTFT ms | request latency ms | J/token | peak alloc MiB | GPU util % | CPU util % |")
    lines.append("|---|---|---|---|---|---|---|---|---|---|---|---|")

    def cell(stats: dict[str, Any]) -> str:
        if stats["mean"] is None:
            return "n/a"
        ci = f" [{_fmt(stats['lo'])}, {_fmt(stats['hi'])}]" if stats["lo"] is not None else ""
        return f"{_fmt(stats['mean'])}{ci}"

    for c in result["curves"]:
        lines.append(
            f"| {c['model']} {c['load_config']} | {c['batch_size']} | {c['n']} | {cell(c['decode_tokens_per_s'])} | "
            f"{cell(c['per_sequence_output_tokens_per_s'])} | {cell(c['tpot_ms'])} | {cell(c['ttft_ms'])} | "
            f"{cell(c['request_latency_ms'])} | {cell(c['gpu_energy_per_output_token_j'])} | "
            f"{cell(c['peak_allocated_mib'])} | {cell(c['gpu_util_mean_pct'])} | {cell(c['cpu_util_mean_pct'])} |"
        )
    lines += ["", "## Thermal sensitivity (trials without thermal clock-event reasons)", ""]
    for s in result["thermal_sensitivity"]:
        lines.append(f"- {s['hypothesis']} {s['model']} {s['load_config']}: ratio {_fmt(s['ratio'])} "
                     f"[{_fmt(s['ci_lo'])}, {_fmt(s['ci_hi'])}] (n {s['n_high']}/{s['n_low']})")
    lines += ["", "## Secondary (descriptive): TPOT growth per batch doubling", ""]
    for s in result["secondary_tpot_scaling"]:
        lines.append(f"- {s['model']} {s['load_config']}: x{_fmt(s['tpot_factor_per_doubling'], '.4f')} per doubling (n={s['n']})")
    if result["exclusions"]:
        lines += ["", "## Excluded trials", ""]
        for e in result["exclusions"]:
            lines.append(f"- session {e['session']} {e['model']} {e['load_config']} B={e['batch_size']} "
                         f"rep {e['repetition']}: {e['exclusion_reason']}")
    return "\n".join(lines) + "\n"


def make_figures(result: dict[str, Any], out_dir: Path) -> list[Path]:
    """Publication figures (PNG, SVG, PDF) from the per-batch curves."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    panels = [
        ("decode_tokens_per_s", "Aggregate decode throughput (tok/s)", True),
        ("tpot_ms", "Time per output token, per sequence (ms)", False),
        ("request_latency_ms", "Per-request latency (ms)", False),
        ("gpu_energy_per_output_token_j", "GPU energy per output token (J)", True),
    ]
    colors = ("#1b6ca8", "#d1495b", "#2e8b57")
    fig, axes = plt.subplots(2, 2, figsize=(10, 7.5), constrained_layout=True)
    for ax, (metric, label, log_y) in zip(axes.flat, panels):
        for (model, cfg), color in zip(CONFIGS, colors):
            rows = [c for c in result["curves"] if c["model"] == model and c["load_config"] == cfg and c[metric]["mean"] is not None]
            if not rows:
                continue
            x = [r["batch_size"] for r in rows]
            y = [r[metric]["mean"] for r in rows]
            lo = [r[metric]["lo"] if r[metric]["lo"] is not None else r[metric]["mean"] for r in rows]
            hi = [r[metric]["hi"] if r[metric]["hi"] is not None else r[metric]["mean"] for r in rows]
            short = model.replace("qwen2.5-", "Qwen2.5-").replace("-instruct", "")
            quant = "NF4" if "nf4" in cfg else "FP16"
            ax.plot(x, y, marker="o", color=color, label=f"{short} {quant}")
            ax.fill_between(x, lo, hi, color=color, alpha=0.2, linewidth=0)
        ax.set_xscale("log", base=2)
        ax.set_xticks(BATCH_SIZES, [str(b) for b in BATCH_SIZES])
        if log_y:
            ax.set_yscale("log")
        ax.set_xlabel("Batch size")
        ax.set_ylabel(label)
        ax.grid(True, which="both", alpha=0.3)
    axes.flat[0].legend(frameon=False)
    fig.suptitle("Phase 2B batch scaling (confirmatory; mean and 95% bootstrap CI)", fontsize=11)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for ext in ("png", "svg", "pdf"):
        path = out_dir / f"phase2b_batch_scaling.{ext}"
        fig.savefig(path, dpi=200 if ext == "png" else None)
        paths.append(path)
    plt.close(fig)
    return paths


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--runs-dir", default=str(RUNS_DIR))
    parser.add_argument("--out", default=str(RESULTS_DIR / "confirmatory" / "phase2b_batch_scaling"))
    args = parser.parse_args(argv)
    runs = find_session_runs(Path(args.runs_dir))
    if not runs:
        print("No confirmatory session runs found.")
        return 1
    result = analyse(load_trials(runs))
    result["run_dirs"] = [p.name for p in runs]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "analysis.json").write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")
    (out / "report.md").write_text(report_markdown(result), encoding="utf-8")
    make_figures(result, out)
    print(report_markdown(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
