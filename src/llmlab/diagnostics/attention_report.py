"""Tables and figure for the Phase 2D attention probe (reads recorded JSON only).

Usage::

    uv run python -m llmlab.diagnostics.attention_report results/diagnostics/phase2d_attention_<stamp>
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

from llmlab.diagnostics.attention_probe import classify_backend, theory_mib


def _observed(rec: dict[str, Any]) -> str:
    # Re-classify from the stored kernel names; the first probe version
    # labelled cuDNN kernels as "flash" (its name contains "flash").
    kernels = rec.get("kernels") or rec.get("kernels_attention_related") or []
    return classify_backend(kernels) if kernels else "n/a"


def _theory_for(rec: dict[str, Any], observed: str) -> dict[str, float]:
    if observed.startswith("math"):
        upcast = "fp32" in observed
        return theory_mib(rec["L"], rec["gqa_mode"], rec["mask_mode"], "math", upcast)
    return theory_mib(rec["L"], rec["gqa_mode"], rec["mask_mode"], "fused", False)


def build(run_dir: Path) -> str:
    probe = json.loads((run_dir / "attention_probe.json").read_text(encoding="utf-8"))
    extras_path = run_dir / "attention_probe_extras.json"
    extras = json.loads(extras_path.read_text(encoding="utf-8")) if extras_path.exists() else {}
    power = probe["preflight"]["values"].get("power_source")
    lines = [
        "# Phase 2D attention probe: generated tables",
        "",
        f"Source: `{run_dir.as_posix()}`. Diagnostic and exploratory. Power during the probe: {power}. "
        "Memory values are allocator measurements and do not depend on the power state. Timings are only indicative.",
        "",
        "## Raw SDPA, Qwen2.5-0.5B shapes (Hq=14, Hkv=2, D=64, FP16, B=1)",
        "",
        "Peak extra = peak allocated during the call minus allocated before it (inputs excluded; "
        "repeat_kv expansion included). Theory uses the backend that was observed.",
        "",
        "| L | GQA handling | mask | requested | reduced-precision math | observed backend | peak extra MiB | theory MiB | measured/theory | median ms |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in probe["raw"]:
        if r["mask_mode"] != "none_causal" and r["L"] != 2048:
            continue
        if r["status"] != "ok":
            lines.append(f"| {r['L']} | {r['gqa_mode']} | {r['mask_mode']} | {r['backend_requested']} | "
                         f"{r['allow_fp16_bf16_reduction_math_sdp']} | {r['status']} | | | | |")
            continue
        obs = _observed(r)
        th = _theory_for(r, obs)["total"]
        lines.append(
            f"| {r['L']} | {r['gqa_mode']} | {r['mask_mode']} | {r['backend_requested']} | "
            f"{r['allow_fp16_bf16_reduction_math_sdp']} | {obs} | {r['peak_extra_mib']:.1f} | {th:.1f} | "
            f"{r['peak_extra_mib'] / th:.2f} | {r['median_ms']:.2f} |"
        )
    lines += [
        "",
        "## Model-level prefill, Qwen2.5-0.5B FP16 (logits_to_keep=1, B=1)",
        "",
        "| attention | SDPA backend restriction | L | status | observed backend | peak extra MiB | median ms |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in probe.get("model", {}).get("prefill", []):
        obs = _observed(r) if r["status"] == "ok" else ""
        peak = f"{r['peak_extra_mib']:.1f}" if r["status"] == "ok" else ""
        ms = f"{r['median_ms']:.0f}" if r["status"] == "ok" else ""
        status = r["status"] + (f" ({r.get('error', '')[:40]})" if r["status"] != "ok" else "")
        lines.append(f"| {r['attn_implementation']} | {r['sdpa_backend'] or '-'} | {r['L']} | {status} | {obs} | {peak} | {ms} |")
    if extras:
        d = extras["dispatch"]
        lines += [
            "",
            "## Dispatch evidence",
            "",
            f"- SDPA priority order: {', '.join(d['priority_order'])}",
            f"- `_fused_sdp_choice`, prefill call as made by Transformers (enable_gqa, no mask, causal): **{d['choice_enable_gqa_no_mask_causal']}**",
            f"- Same call shape, decode step (q_len 1): **{d['choice_enable_gqa_decode_step']}**",
            f"- Same call with K/V repeated to 14 heads: **{d['choice_repeat_kv_no_mask_causal']}**",
            f"- Eligibility with enable_gqa: {', '.join(d['eligibility_stdout'])}",
        ]
        for w in d["eligibility_stderr_warnings"]:
            lines.append(f"- torch warning: `{w.split('Warning: ', 1)[-1][:220]}`")
        lines += ["", "## Numerical agreement with eager (last-token logits, 32 greedy tokens)", "",
                  "| L | variant | max abs logit diff | mean abs logit diff | argmax equal | greedy tokens equal |",
                  "|---|---|---|---|---|---|"]
        for v in extras["cudnn_validation"]:
            lines.append(f"| {v['L']} | {v['variant']} | {v['last_logits_max_abs_diff']:.4f} | "
                         f"{v['last_logits_mean_abs_diff']:.5f} | {v['argmax_equal']} | "
                         f"{v['greedy_tokens_equal']}/{v['greedy_tokens_total']} |")
    return "\n".join(lines) + "\n"


def figure(run_dir: Path, out_dir: Path) -> list[Path]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    probe = json.loads((run_dir / "attention_probe.json").read_text(encoding="utf-8"))
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
    series = {
        "eager": ("eager", None, "#555555"),
        "SDPA default (math, FP32)": ("sdpa", "default", "#d1495b"),
        "SDPA cuDNN": ("sdpa", "cudnn", "#1b6ca8"),
    }
    for label, (attn, backend, color) in series.items():
        pts = [(r["L"], r["peak_extra_mib"], r["median_ms"]) for r in probe["model"]["prefill"]
               if r["status"] == "ok" and r["attn_implementation"] == attn and r["sdpa_backend"] == backend]
        if pts:
            x, mem, ms = zip(*sorted(pts))
            axes[0].plot(x, mem, marker="o", color=color, label=label)
            axes[1].plot(x, ms, marker="o", color=color, label=label)
    for ax, ylabel in zip(axes, ("Peak extra memory during prefill (MiB)", "Prefill time (ms, indicative, on battery)")):
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.set_xticks([1024, 2048, 4096], ["1024", "2048", "4096"])
        ax.set_xlabel("Prompt length (tokens)")
        ax.set_ylabel(ylabel)
        ax.grid(True, which="both", alpha=0.3)
    axes[0].legend(frameon=False)
    fig.suptitle("Qwen2.5-0.5B FP16 prefill: attention path vs memory and time (diagnostic; memory: single measurement, time: median of 3)", fontsize=10)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for ext in ("png", "svg", "pdf"):
        p = out_dir / f"phase2d_attention_prefill.{ext}"
        fig.savefig(p, dpi=200 if ext == "png" else None)
        paths.append(p)
    plt.close(fig)
    return paths


def main(argv: list[str] | None = None) -> int:
    args = argv if argv is not None else sys.argv[1:]
    run_dir = Path(args[0])
    text = build(run_dir)
    (run_dir / "report.md").write_text(text, encoding="utf-8")
    figure(run_dir, run_dir)
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
