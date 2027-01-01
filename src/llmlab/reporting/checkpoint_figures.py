"""Research-checkpoint figures from derived analysis outputs (measured data only).

Each figure reads the derived JSON of an analysis module. When its input does not
exist yet, the figure is not drawn and the reason is listed in ``figures.json``.
Nothing is estimated or simulated to fill a gap.

Usage::

    uv run python -m llmlab.reporting.checkpoint_figures --out results/reports/checkpoint_20261219/figures
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Callable

from llmlab.paths import RESULTS_DIR, RUNS_DIR

# Reference palette (dataviz skill, light mode): fixed slot order, never cycled.
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]
MARKERS = ["o", "s", "^", "D", "v", "P"]
LINESTYLES = ["-", "--", "-.", ":", (0, (5, 1)), (0, (3, 1, 1, 1))]
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
DEDICATED_VRAM_MIB = 4096
HW_NOTE = "RTX 3050 Laptop 4 GiB, Windows 11, AC power"


def _style():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
        "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "axes.titlecolor": INK, "xtick.color": INK2,
        "ytick.color": INK2, "text.color": INK, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
        "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 2, "lines.markersize": 6,
        "font.size": 9, "axes.titlesize": 10, "legend.frameon": False, "legend.fontsize": 8,
    })
    return plt


def _save(fig, out: Path, name: str) -> list[str]:
    paths = []
    for ext in ("png", "svg", "pdf"):
        p = out / f"{name}.{ext}"
        fig.savefig(p, dpi=200, bbox_inches="tight")
        paths.append(str(p))
    return paths


def _load(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def _latest(pattern: str, rel: str) -> Path | None:
    hits = sorted(p / rel for p in RUNS_DIR.glob(pattern) if (p / rel).exists())
    return hits[-1] if hits else None


def _label_config(model: str, cfg: str) -> str:
    size = "0.5B" if "0.5b" in model else "1.5B" if "1.5b" in model else model
    quant = "NF4" if "nf4" in cfg else "FP16"
    return f"Qwen2.5-{size} {quant}"


# ------------------------------------------------------------------ 2B
def fig_batch(out: Path, metric: str, name: str, ylabel: str, title: str) -> dict[str, Any]:
    res = _load(RESULTS_DIR / "confirmatory" / "phase2b_batch_scaling" / "analysis.json")
    if not res:
        return {"status": "skipped", "reason": "Phase 2B analysis.json not found"}
    plt = _style()
    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    configs = sorted({(c["model"], c["load_config"]) for c in res["curves"]})
    for i, (model, cfg) in enumerate(configs):
        rows = sorted((c for c in res["curves"] if (c["model"], c["load_config"]) == (model, cfg)
                       and c[metric]["mean"] is not None), key=lambda c: c["batch_size"])
        if not rows:
            continue
        x = [r["batch_size"] for r in rows]
        y = [r[metric]["mean"] for r in rows]
        lo = [r[metric]["mean"] - r[metric]["lo"] if r[metric]["lo"] is not None else 0 for r in rows]
        hi = [r[metric]["hi"] - r[metric]["mean"] if r[metric]["hi"] is not None else 0 for r in rows]
        label = _label_config(model, cfg)
        ax.errorbar(x, y, yerr=[lo, hi], color=SERIES[i], marker=MARKERS[i], linestyle=LINESTYLES[i],
                    capsize=2, elinewidth=1, label=label)
        ax.annotate(label, (x[-1], y[-1]), xytext=(4, 0), textcoords="offset points", fontsize=7.5,
                    color=INK, va="center")
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xticks([1, 2, 4, 8, 16, 32], labels=["1", "2", "4", "8", "16", "32"])
    ax.set_xlabel("batch size")
    ax.set_ylabel(ylabel)
    ax.set_title(title, loc="left")
    ax.legend(loc="best")
    n_sessions = len(res.get("sessions", []))
    fig.text(0.01, -0.04, f"Mean with 95% bootstrap CI over {n_sessions} sessions × 10 repetitions. "
             f"Input 128, output 64 tokens. {HW_NOTE}.", fontsize=7, color=INK2)
    paths = _save(fig, out, name)
    plt.close(fig)
    return {"status": "ok", "paths": paths, "source": "results/confirmatory/phase2b_batch_scaling/analysis.json"}


# ------------------------------------------------------------------ 2C
def _capacity() -> tuple[dict | None, Path | None]:
    path = _latest("*oversub_context_2c*", "derived/capacity_2c.json")
    return (_load(path), path) if path else (None, None)


def fig_context(out: Path, field: str, name: str, ylabel: str, title: str, vram_line: bool) -> dict[str, Any]:
    res, path = _capacity()
    if not res:
        return {"status": "skipped", "reason": "Phase 2C derived/capacity_2c.json not found"}
    plt = _style()
    fig, ax = plt.subplots(figsize=(5.6, 3.8))
    for i, (label, g) in enumerate(sorted(res["groups"].items())):
        pts = [p for p in g["per_length"] if p.get(field) is not None]
        if not pts:
            continue
        x, y = [p["L"] for p in pts], [p[field] for p in pts]
        model, cfg = label.split("|")
        name_ = _label_config(model, cfg) + (" cuDNN" if "cudnn" in cfg else " SDPA default")
        ax.plot(x, y, color=SERIES[i], marker=MARKERS[i], linestyle=LINESTYLES[i], label=name_)
        spilled = [p for p in pts if p.get("direct_spill_any") or p.get("inferred_spill_any")]
        if spilled:  # hollow ring marks measurements with spill into shared system memory
            ax.scatter([p["L"] for p in spilled], [p[field] for p in spilled], s=90, facecolors="none",
                       edgecolors=INK, linewidths=1.2, zorder=5)
    if vram_line:
        ax.axhline(DEDICATED_VRAM_MIB, color=INK2, linewidth=1, linestyle=":")
        ax.annotate("dedicated VRAM (4096 MiB)", (ax.get_xlim()[0], DEDICATED_VRAM_MIB), xytext=(4, 3),
                    textcoords="offset points", fontsize=7, color=INK2)
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xlabel("prompt length (tokens)")
    ax.set_ylabel(ylabel)
    ax.set_title(title, loc="left")
    ax.legend(loc="upper left")
    fig.text(0.01, -0.04, "Median of 3 repetitions, B = 1, 32 output tokens. Ringed points: spill into shared "
             f"system memory (direct PDH measure or reserved > dedicated). {HW_NOTE}.", fontsize=7, color=INK2)
    paths = _save(fig, out, name)
    plt.close(fig)
    return {"status": "ok", "paths": paths, "source": str(path.relative_to(RESULTS_DIR.parent))}


# ------------------------------------------------------------------ 2D-F
def fig_attention(out: Path) -> dict[str, Any]:
    root = RESULTS_DIR / "confirmatory" / "phase2d_backends"
    hits = sorted(root.glob("*/derived/attention_backends.json"))
    if not hits:
        return {"status": "skipped", "reason": "Phase 2D-F derived/attention_backends.json not found"}
    res = _load(hits[-1])
    plt = _style()
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.6))
    arms = ["eager", "sdpa_default", "sdpa_math", "sdpa_cudnn", "sdpa_math_reduced"]
    names = {"eager": "eager", "sdpa_default": "SDPA default", "sdpa_math": "SDPA math (explicit)",
             "sdpa_cudnn": "SDPA cuDNN", "sdpa_math_reduced": "SDPA math, reduced precision (exploratory)"}
    for i, arm in enumerate(arms):
        cells = res["table"].get(arm, {})
        Ls = sorted(int(L) for L in cells)
        for ax, key in ((axes[0], "peak_extra_mib"), (axes[1], "time_ms")):
            pts = [(L, cells[str(L)][key]["median"]) for L in Ls if cells[str(L)][key]["median"] is not None]
            if pts:
                ax.plot(*zip(*pts), color=SERIES[i], marker=MARKERS[i], linestyle=LINESTYLES[i], label=names[arm])
    for ax, title, ylab in ((axes[0], "Peak extra prefill memory", "MiB above model weights"),
                            (axes[1], "Prefill time", "ms (CUDA events, median)")):
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.set_xlabel("prompt length (tokens)")
        ax.set_ylabel(ylab)
        ax.set_title(title, loc="left")
    axes[1].legend(loc="upper left")
    fig.text(0.01, -0.04, f"Qwen2.5-0.5B FP16, B = 1, 10 timed calls per cell over ABBA blocks. {HW_NOTE}.",
             fontsize=7, color=INK2)
    paths = _save(fig, out, "attention_backends")
    plt.close(fig)
    return {"status": "ok", "paths": paths, "source": str(hits[-1].relative_to(RESULTS_DIR.parent))}


# ------------------------------------------------------------------ 2E
def fig_kv(out: Path) -> dict[str, Any]:
    paths = sorted(p for p in RUNS_DIR.glob("*kv_cache_2e*/derived/kv_cache_2e.json"))
    if not paths:
        return {"status": "skipped", "reason": "Phase 2E derived/kv_cache_2e.json not found"}
    res = _load(paths[-1])
    cells = [c for c in res["cells"] if "geo_mean_ratio_cache_over_nocache" in c]
    if not cells:
        return {"status": "skipped", "reason": "no cell with a ratio"}
    plt = _style()
    fig, ax = plt.subplots(figsize=(6.0, 0.32 * len(cells) + 1.2))
    configs = sorted({(c["model"], c["load_config"]) for c in cells})
    cells.sort(key=lambda c: (configs.index((c["model"], c["load_config"])), c["input_tokens"], c["output_tokens"],
                              c["batch_size"]))
    for y, c in enumerate(cells):
        i = configs.index((c["model"], c["load_config"]))
        r, (lo, hi) = c["geo_mean_ratio_cache_over_nocache"], c["ci95"]
        ax.plot([lo, hi], [y, y], color=SERIES[i], linewidth=2)
        ax.plot([r], [y], marker=MARKERS[i], color=SERIES[i], markersize=6)
    ax.set_yticks(range(len(cells)), labels=[f"{_label_config(c['model'], c['load_config'])}  in {c['input_tokens']} "
                                             f"out {c['output_tokens']} B {c['batch_size']}" for c in cells],
                  fontsize=7)
    ax.axvline(1.0, color=INK2, linewidth=1, linestyle=":")
    ax.set_xscale("log")
    ax.invert_yaxis()
    ax.set_xlabel("end-to-end time ratio, cache on / cache off (geometric mean, 95% CI; < 1 = cache faster)")
    ax.set_title("KV cache effect on end-to-end generation time", loc="left")
    fig.text(0.01, -0.03, f"Paired repetitions; decisions use permutation tests with Holm per model. {HW_NOTE}.",
             fontsize=7, color=INK2)
    out_paths = _save(fig, out, "kv_cache_effect")
    plt.close(fig)
    return {"status": "ok", "paths": out_paths, "source": str(paths[-1].relative_to(RESULTS_DIR.parent))}


# ------------------------------------------------------------------ Phase 3 pilot
def _pilot_points() -> list[dict[str, Any]]:
    """One point per run and dataset. A rescored summary, when present, replaces the recorded one."""
    pts = []
    for summary in sorted((RESULTS_DIR / "evals" / "pilot").glob("*/summary.json")):
        rescored = RESULTS_DIR / "evals" / "pilot_rescored" / summary.parent.name / "summary.json"
        s = _load(rescored) or _load(summary)
        run = s["run"]
        for ds, d in s["datasets"].items():
            mode = "normalized" if ds != "ifeval" else None
            acc = d[mode]["accuracy"] if mode and d.get(mode) else (d.get("ifeval") or {}).get("prompt_strict")
            ci = d[mode]["accuracy_ci95"] if mode and d.get(mode) else None
            pts.append({"model": run["model"], "mode": run["mode"], "dataset": ds, "accuracy": acc, "ci": ci,
                        "n": d["n"], "vram": d.get("peak_vram_mib_max"), "latency": d.get("latency_s_median")})
    return pts


def fig_accuracy(out: Path, xkey: str, name: str, xlabel: str) -> dict[str, Any]:
    pts = [p for p in _pilot_points() if p["accuracy"] is not None and p[xkey] is not None]
    if not pts:
        return {"status": "skipped", "reason": "no Phase 3 pilot summary.json found"}
    plt = _style()
    datasets = sorted({p["dataset"] for p in pts})
    # Color = model family, marker shape = model within the family, open marker = thinking mode. Three colors
    # is the most that stay distinguishable pairwise in a scatter (validated), so more families are refused.
    series = sorted({(p["model"], p["mode"]) for p in pts})
    families: dict[str, list[str]] = {}
    for model in sorted({p["model"] for p in pts}):
        families.setdefault(model.split("-")[0], []).append(model)
    if len(families) > 3 or max(map(len, families.values())) > len(MARKERS):
        return {"status": "skipped", "reason": f"{len(families)} model families (limit 3) or more than "
                                               f"{len(MARKERS)} models in one; split the figure"}
    fig, axes = plt.subplots(1, len(datasets), figsize=(3.1 * len(datasets), 3.2), sharey=True, squeeze=False)
    for ax, ds in zip(axes[0], datasets):
        for s in series:
            family = s[0].split("-")[0]
            color, marker = SERIES[list(families).index(family)], MARKERS[families[family].index(s[0])]
            thinking = s[1] == "thinking"
            for p in (q for q in pts if q["dataset"] == ds and (q["model"], q["mode"]) == s):
                yerr = None
                if p["ci"]:
                    yerr = [[p["accuracy"] - p["ci"][0]], [p["ci"][1] - p["accuracy"]]]
                ax.errorbar([p[xkey]], [p["accuracy"]], yerr=yerr, color=color, marker=marker,
                            linestyle="none", capsize=2, elinewidth=1, markersize=8,
                            markerfacecolor="white" if thinking else color, markeredgewidth=1.5,
                            label=f"{s[0]}{' (thinking)' if thinking else ''}" if ds == datasets[0] else None)
        ax.set_title(ds, loc="left")
        ax.set_xlabel(xlabel)
        if xkey == "latency":  # spans 0.1 s to over 60 s; the same decades in every panel
            ax.set_xscale("log")
            ax.set_xlim(0.08, 120)
            ax.set_xticks([0.1, 1, 10, 100], ["0.1", "1", "10", "100"])
        else:
            ax.set_xlim(0, 1.1 * max(p[xkey] for p in pts))
        ax.set_ylim(0, 1)
    axes[0][0].set_ylabel("normalized accuracy\n(IFEval: prompt strict)")
    fig.legend(loc="upper center", bbox_to_anchor=(0.5, -0.05), ncol=min(4, len(series)))
    n = ", ".join(str(x) for x in sorted({p["n"] for p in pts}))
    fig.text(0.01, -0.28, f"Pilot on the validation pool only (n = {n} per dataset); Wilson 95% CIs. Not "
             f"benchmark claims. {HW_NOTE}.", fontsize=7, color=INK2)
    paths = _save(fig, out, name)
    plt.close(fig)
    return {"status": "ok", "paths": paths,
            "source": "results/evals/pilot_rescored/*/summary.json, else results/evals/pilot/*/summary.json"}


FIGURES: dict[str, Callable[[Path], dict[str, Any]]] = {
    "batch_vs_throughput": lambda o: fig_batch(o, "decode_tokens_per_s", "batch_vs_throughput",
                                               "decode throughput (tokens/s, all sequences)",
                                               "Batch size vs decode throughput"),
    "batch_vs_energy_per_token": lambda o: fig_batch(o, "gpu_energy_per_output_token_j", "batch_vs_energy_per_token",
                                                     "GPU energy per output token (J)",
                                                     "Batch size vs energy per output token"),
    "context_vs_memory": lambda o: fig_context(o, "max_peak_reserved_mib", "context_vs_memory",
                                               "peak reserved GPU memory (MiB)", "Prompt length vs memory", True),
    "context_vs_ttft": lambda o: fig_context(o, "median_ttft_ms", "context_vs_ttft", "time to first token (ms)",
                                             "Prompt length vs time to first token", False),
    "attention_backends": fig_attention,
    "kv_cache_effect": fig_kv,
    "accuracy_vs_vram": lambda o: fig_accuracy(o, "vram", "accuracy_vs_vram", "peak allocated VRAM (MiB)"),
    "accuracy_vs_latency": lambda o: fig_accuracy(o, "latency", "accuracy_vs_latency", "median latency per item (s)"),
}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    manifest = {}
    for key, fn in FIGURES.items():
        try:
            manifest[key] = fn(args.out)
        except Exception as error:  # noqa: BLE001 - reported, not hidden
            manifest[key] = {"status": "error", "reason": f"{type(error).__name__}: {error}"}
        print(f"{key}: {manifest[key]['status']} {manifest[key].get('reason', '')}")
    (args.out / "figures.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
