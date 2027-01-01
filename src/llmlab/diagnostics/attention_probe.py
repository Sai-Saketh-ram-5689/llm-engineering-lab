"""Phase 2D: why does SDPA use more memory than eager attention here?

Three parts, all on the GPU, all memory-focused (timings are secondary):

1. ``call_args``: record what Transformers actually passes to
   ``F.scaled_dot_product_attention`` for Qwen2 (mask, is_causal, enable_gqa,
   dtypes, shapes) during a prefill and the first decode step.
2. ``raw``: SDPA microbenchmark with Qwen2.5-0.5B attention shapes
   (Hq=14, Hkv=2, D=64) across backend x mask form x GQA handling x the
   math-backend reduced-precision switch. Records which kernels ran
   (torch.profiler), backend eligibility messages, peak extra memory and a
   theoretical estimate.
3. ``model``: Qwen2.5-0.5B FP16 prefill (logits_to_keep=1) under eager,
   default SDPA and SDPA restricted to each backend.

Usage::

    uv run python -m llmlab.diagnostics.attention_probe --out results/diagnostics/phase2d_<stamp>
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import math
import time
import warnings
from pathlib import Path
from typing import Any, Callable

MIB = 2**20
QWEN05 = {"hq": 14, "hkv": 2, "d": 64}
# Never request more than this from the raw microbenchmark (theory-based skip),
# so that no variant spills into shared system memory.
RAW_BUDGET_MIB = 2200


# ------------------------------------------------------------------ helpers
def _kernel_names(fn: Callable[[], Any]) -> list[str]:
    """CUDA kernel names launched by ``fn`` (one profiled call)."""
    import torch
    from torch.profiler import ProfilerActivity, profile

    with profile(activities=[ProfilerActivity.CUDA, ProfilerActivity.CPU]) as prof:
        fn()
        torch.cuda.synchronize()
    names = set()
    for evt in prof.events():
        device_type = getattr(evt, "device_type", None)
        if device_type is not None and "CUDA" in str(device_type):
            names.add(evt.name)
    return sorted(names)


def classify_backend(kernels: list[str]) -> str:
    """Map kernel names to an SDPA backend label (heuristic on CUDA names)."""
    names = [k.lower() for k in kernels]
    # cuDNN's fused kernel names contain "flash", so check cuDNN first.
    if any("cudnn" in k and "sdpa" in k for k in names):
        return "cudnn"
    if any("fmha" in k or "memeffattention" in k for k in names):
        return "efficient"
    if any("flash" in k for k in names):
        return "flash"
    # Both the warp softmax (rows <= 1024) and the block softmax
    # (cunn_SoftMaxForward{,Smem,Reg}) carry <input, output, accumulate>
    # template arguments in the mangled name. The rotary embedding also runs
    # FP32 matmuls, so sgemm alone is not specific to attention at model level.
    softmax = [k for k in names if "softmax_warp_forward" in k or "softmaxforward" in k]
    if softmax:
        if any("ifff" in k for k in softmax):
            return "math (fp32 GEMMs)"
        if any("halfeff" in k for k in softmax):
            return "unfused (fp16 scores, fp32 softmax output)"
        return "math (fp16 GEMMs)"
    return "unknown"


def _peak_extra(fn: Callable[[], Any]) -> tuple[float, float]:
    """(peak allocated above the starting level, peak reserved), in MiB."""
    import torch

    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    out = fn()
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated() - base
    reserved = torch.cuda.max_memory_reserved()
    del out
    return peak / MIB, reserved / MIB


def _time_ms(fn: Callable[[], Any], reps: int = 5) -> float:
    import torch

    times = []
    for _ in range(reps):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        times.append((time.perf_counter() - t0) * 1000)
    times.sort()
    return times[len(times) // 2]


def _eligibility(q, k, v, mask, is_causal: bool, gqa: bool) -> dict[str, Any]:
    """torch's own backend checks, with the warning text that explains a refusal."""
    import torch

    out: dict[str, Any] = {}
    try:
        params = torch.backends.cuda.SDPAParams(q, k, v, mask, 0.0, is_causal, gqa)
    except Exception as error:  # noqa: BLE001
        return {"error": f"SDPAParams unavailable: {error}"}
    checks = {
        "flash": torch.backends.cuda.can_use_flash_attention,
        "efficient": torch.backends.cuda.can_use_efficient_attention,
    }
    cudnn = getattr(torch.backends.cuda, "can_use_cudnn_attention", None)
    if cudnn is not None:
        checks["cudnn"] = cudnn
    for name, fn in checks.items():
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            ok = bool(fn(params, True))
        out[name] = {"usable": ok, "reasons": [str(w.message)[:300] for w in caught]}
    return out


# ------------------------------------------------------------------ theory
def theory_mib(L: int, gqa_mode: str, mask_mode: str, backend: str, upcast: bool, b: int = 1) -> dict[str, float]:
    """Theoretical extra memory (MiB) for one SDPA call, by component.

    Assumptions (stated, not verified here): the math backend materialises
    QK^T scores and the softmax output at full size (L x L per head), in FP32
    when ``upcast`` is True, otherwise FP16; it upcasts Q/K/V copies too when
    ``upcast``. Fused backends keep O(L) state (output + FP32 logsumexp).
    """
    hq, hkv, d = QWEN05["hq"], QWEN05["hkv"], QWEN05["d"]
    elt = 4 if upcast else 2
    parts: dict[str, float] = {
        "output": b * hq * L * d * 2,
    }
    if gqa_mode == "repeat_kv":
        parts["repeated_kv"] = 2 * b * hq * L * d * 2
    if mask_mode == "bool_4d":
        parts["mask"] = b * L * L * 1
    elif mask_mode == "float_4d":
        parts["mask"] = b * L * L * 2
    if backend == "math":
        parts["scores"] = b * hq * L * L * elt
        parts["softmax"] = b * hq * L * L * elt
        if upcast:
            parts["qkv_fp32_copies"] = (b * hq * L * d + 2 * b * (hq if gqa_mode == "repeat_kv" else hkv) * L * d) * 4
    else:
        parts["logsumexp"] = b * hq * L * 4
    mib = {k: v / MIB for k, v in parts.items()}
    mib["total"] = sum(mib.values())
    return mib


# ------------------------------------------------------------------ part 1
def call_args(model, tokenizer, L: int) -> list[dict[str, Any]]:
    """Record SDPA call arguments during prefill and one decode step."""
    import torch
    import torch.nn.functional as F

    from llmlab.workloads import synthetic_batch

    calls: list[dict[str, Any]] = []
    original = F.scaled_dot_product_attention

    def spy(query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False, scale=None, **kw):
        if len(calls) < 400:
            calls.append({
                "q": list(query.shape), "k": list(key.shape), "v": list(value.shape),
                "dtype": str(query.dtype),
                "mask": None if attn_mask is None else {"shape": list(attn_mask.shape), "dtype": str(attn_mask.dtype)},
                "is_causal": bool(is_causal), "enable_gqa": bool(kw.get("enable_gqa", False)),
                "scale": scale, "dropout_p": dropout_p,
            })
        return original(query, key, value, attn_mask=attn_mask, dropout_p=dropout_p, is_causal=is_causal, scale=scale, **kw)

    batch = synthetic_batch(tokenizer, L, 1, model.device)
    F.scaled_dot_product_attention = spy
    try:
        with torch.inference_mode():
            model.generate(**batch, max_new_tokens=2, min_new_tokens=2, do_sample=False,
                           pad_token_id=tokenizer.pad_token_id)
    finally:
        F.scaled_dot_product_attention = original
    # Collapse identical per-layer calls.
    unique: list[dict[str, Any]] = []
    for c in calls:
        for u in unique:
            if all(u[k] == c[k] for k in c):
                u["count"] += 1
                break
        else:
            unique.append({**c, "count": 1})
    return unique


# ------------------------------------------------------------------ part 2
BACKENDS = ("default", "math", "efficient", "flash", "cudnn")


def _backend_ctx(name: str):
    from torch.nn.attention import SDPBackend, sdpa_kernel

    if name == "default":
        return contextlib.nullcontext()
    mapping = {
        "math": SDPBackend.MATH,
        "efficient": SDPBackend.EFFICIENT_ATTENTION,
        "flash": SDPBackend.FLASH_ATTENTION,
        "cudnn": SDPBackend.CUDNN_ATTENTION,
    }
    return sdpa_kernel([mapping[name]])


def raw_variant(L: int, gqa_mode: str, mask_mode: str, backend: str, allow_reduced_math: bool) -> dict[str, Any]:
    """One raw SDPA measurement."""
    import torch
    import torch.nn.functional as F

    from llmlab.memory import cuda_cleanup, is_oom_error

    hq, hkv, d = QWEN05["hq"], QWEN05["hkv"], QWEN05["d"]
    upcast_expected = backend == "math" and not allow_reduced_math
    est_backend = "math" if backend in ("math",) else backend
    theory = theory_mib(L, gqa_mode, mask_mode, est_backend if est_backend != "default" else "fused", upcast_expected)
    rec: dict[str, Any] = {
        "L": L, "gqa_mode": gqa_mode, "mask_mode": mask_mode, "backend_requested": backend,
        "allow_fp16_bf16_reduction_math_sdp": allow_reduced_math,
        "theory_mib": theory,
    }
    worst = theory_mib(L, gqa_mode, mask_mode, "math", True)["total"]
    if worst > RAW_BUDGET_MIB and backend in ("math", "default"):
        rec.update(status="skipped_budget", note=f"worst-case theory {worst:.0f} MiB > {RAW_BUDGET_MIB}")
        return rec

    torch.manual_seed(0)
    dev = "cuda"
    q = torch.randn(1, hq, L, d, device=dev, dtype=torch.float16)
    k = torch.randn(1, hkv, L, d, device=dev, dtype=torch.float16)
    v = torch.randn(1, hkv, L, d, device=dev, dtype=torch.float16)
    causal_bool = torch.ones(L, L, device=dev, dtype=torch.bool).tril()[None, None]
    mask = None
    is_causal = mask_mode == "none_causal"
    if mask_mode == "bool_4d":
        mask = causal_bool
    elif mask_mode == "float_4d":
        mask = torch.zeros(1, 1, L, L, device=dev, dtype=torch.float16).masked_fill(~causal_bool, float("-inf"))
    del causal_bool

    def call():
        kk, vv, kw = k, v, {}
        if gqa_mode == "repeat_kv":
            kk = k[:, :, None].expand(1, hkv, hq // hkv, L, d).reshape(1, hq, L, d)
            vv = v[:, :, None].expand(1, hkv, hq // hkv, L, d).reshape(1, hq, L, d)
        else:
            kw["enable_gqa"] = True
        with _backend_ctx(backend):
            return F.scaled_dot_product_attention(q, kk, vv, attn_mask=mask, is_causal=is_causal, **kw)

    previous = torch.backends.cuda.fp16_bf16_reduction_math_sdp_allowed()
    torch.backends.cuda.allow_fp16_bf16_reduction_math_sdp(allow_reduced_math)
    try:
        kk_e = k[:, :, None].expand(1, hkv, hq // hkv, L, d).reshape(1, hq, L, d) if gqa_mode == "repeat_kv" else k
        vv_e = v[:, :, None].expand(1, hkv, hq // hkv, L, d).reshape(1, hq, L, d) if gqa_mode == "repeat_kv" else v
        rec["eligibility"] = _eligibility(q, kk_e, vv_e, mask, is_causal, gqa_mode == "enable_gqa")
        del kk_e, vv_e
        peak, reserved = _peak_extra(call)
        rec.update(status="ok", peak_extra_mib=peak, peak_reserved_mib=reserved)
        rec["kernels"] = _kernel_names(call)
        rec["backend_observed"] = classify_backend(rec["kernels"])
        rec["median_ms"] = _time_ms(call)
        ref = None
        if L <= 2048:
            # Numerical agreement with an FP32 reference (sanity check).
            qf, kf, vf = q.float(), k.float(), v.float()
            kf = kf[:, :, None].expand(1, hkv, hq // hkv, L, d).reshape(1, hq, L, d)
            vf = vf[:, :, None].expand(1, hkv, hq // hkv, L, d).reshape(1, hq, L, d)
            with _backend_ctx("math"):
                ref = F.scaled_dot_product_attention(qf, kf, vf, is_causal=True)
            rec["max_abs_err_vs_fp32"] = float((call().float() - ref).abs().max())
            del ref, qf, kf, vf
    except Exception as error:  # noqa: BLE001 - recorded
        rec.update(status="oom" if is_oom_error(error) else "error", error=str(error)[:500])
    finally:
        torch.backends.cuda.allow_fp16_bf16_reduction_math_sdp(previous)
        del q, k, v, mask
        cuda_cleanup()
    return rec


def run_raw(lengths: list[int]) -> list[dict[str, Any]]:
    out = []
    for L in lengths:
        for gqa_mode in ("repeat_kv", "enable_gqa"):
            for mask_mode in ("none_causal", "bool_4d", "float_4d"):
                for backend in BACKENDS:
                    flags = (False, True) if backend in ("math", "default") else (False,)
                    for allow in flags:
                        rec = raw_variant(L, gqa_mode, mask_mode, backend, allow)
                        out.append(rec)
                        print(f"raw L={L} {gqa_mode:10} {mask_mode:11} {backend:9} reduce={allow!s:5} -> "
                              f"{rec['status']:14} peak {rec.get('peak_extra_mib', float('nan')):8.1f} MiB "
                              f"(theory {rec['theory_mib']['total']:8.1f}) {rec.get('backend_observed', '')}")
    return out


# ------------------------------------------------------------------ part 3
def run_model(lengths: list[int]) -> dict[str, Any]:
    import torch

    from llmlab.loader import LoadConfig, load_model, unload
    from llmlab.memory import cuda_cleanup, is_oom_error
    from llmlab.registry import get_model
    from llmlab.workloads import synthetic_batch

    spec = get_model("qwen2.5-0.5b-instruct")
    result: dict[str, Any] = {"model": spec.key, "revision": spec.revision, "call_args": {}, "prefill": []}
    for attn in ("eager", "sdpa"):
        loaded = load_model(spec, LoadConfig(precision="fp16", attn_implementation=attn))
        model, tok = loaded.model, loaded.tokenizer
        try:
            if attn == "sdpa":
                result["call_args"]["L=512"] = call_args(model, tok, 512)
            variants = ["eager"] if attn == "eager" else ["default", "math", "efficient", "flash", "cudnn"]
            for variant in variants:
                for L in lengths:
                    batch = synthetic_batch(tok, L, 1, model.device)

                    def prefill():
                        ctx = contextlib.nullcontext() if attn == "eager" else _backend_ctx(variant)
                        with torch.inference_mode(), ctx:
                            return model(**batch, use_cache=True, logits_to_keep=1)

                    rec: dict[str, Any] = {"attn_implementation": attn, "sdpa_backend": variant if attn == "sdpa" else None, "L": L}
                    try:
                        peak, reserved = _peak_extra(prefill)
                        rec.update(status="ok", peak_extra_mib=peak, peak_reserved_mib=reserved,
                                   exceeds_dedicated=reserved > torch.cuda.get_device_properties(0).total_memory / MIB)
                        rec["kernels_attention_related"] = [
                            k for k in _kernel_names(prefill)
                            if any(s in k.lower() for s in ("flash", "fmha", "attention", "softmax", "cudnn", "gemm", "bmm"))
                        ][:40]
                        rec["backend_observed"] = classify_backend(rec["kernels_attention_related"])
                        rec["median_ms"] = _time_ms(prefill, reps=3)
                    except Exception as error:  # noqa: BLE001
                        rec.update(status="oom" if is_oom_error(error) else "error", error=str(error)[:400])
                        cuda_cleanup()
                    result["prefill"].append(rec)
                    print(f"model {attn:5} {variant:9} L={L:5} -> {rec['status']:6} peak {rec.get('peak_extra_mib', float('nan')):8.1f} MiB  {rec.get('backend_observed', '')}")
                    del batch
                    cuda_cleanup()
        finally:
            unload(loaded)
            cuda_cleanup()
    return result


# ------------------------------------------------------------------ part 4
_REASON_SCRIPT = r"""
import torch
q = torch.randn(1, 14, 256, 64, device="cuda", dtype=torch.float16)
k = torch.randn(1, 2, 256, 64, device="cuda", dtype=torch.float16)
p = torch.backends.cuda.SDPAParams(q, k, k, None, 0.0, True, True)
print("efficient_gqa", torch.backends.cuda.can_use_efficient_attention(p, True), flush=True)
print("flash_gqa", torch.backends.cuda.can_use_flash_attention(p, True), flush=True)
print("cudnn_gqa", torch.backends.cuda.can_use_cudnn_attention(p, True), flush=True)
"""


def dispatch_explain() -> dict[str, Any]:
    """Torch's own dispatch decision for the call Transformers makes.

    ``torch._fused_sdp_choice`` is a private API; its result is recorded as
    evidence next to the kernel names, not relied on alone.
    """
    import subprocess
    import sys

    import torch
    from torch.nn.attention import SDPBackend

    names = {int(v.value): k for k, v in SDPBackend.__members__.items()}
    q = torch.randn(1, 14, 256, 64, device="cuda", dtype=torch.float16)
    k = torch.randn(1, 2, 256, 64, device="cuda", dtype=torch.float16)
    kr = k.repeat_interleave(7, 1)
    out: dict[str, Any] = {
        "priority_order": [names.get(i, i) for i in torch._C._get_sdp_priority_order()],
        "choice_enable_gqa_no_mask_causal": names[torch._fused_sdp_choice(q, k, k, None, 0.0, True, enable_gqa=True)],
        "choice_repeat_kv_no_mask_causal": names[torch._fused_sdp_choice(q, kr, kr, None, 0.0, True)],
        "choice_enable_gqa_decode_step": names[
            torch._fused_sdp_choice(q[:, :, :1], k, k, None, 0.0, False, enable_gqa=True)
        ],
    }
    proc = subprocess.run([sys.executable, "-c", _REASON_SCRIPT], capture_output=True, text=True, timeout=120)
    out["eligibility_stdout"] = proc.stdout.strip().splitlines()
    out["eligibility_stderr_warnings"] = [
        line.strip() for line in proc.stderr.splitlines() if "Warning" in line
    ]
    return out


def validate_cudnn(lengths: list[int], gen_tokens: int = 32) -> list[dict[str, Any]]:
    """Numerical agreement of cuDNN / math SDPA with eager attention at model level."""
    import torch

    from llmlab.loader import LoadConfig, load_model, unload
    from llmlab.memory import cuda_cleanup
    from llmlab.registry import get_model
    from llmlab.workloads import synthetic_batch

    spec = get_model("qwen2.5-0.5b-instruct")
    logits: dict[tuple[str, int], Any] = {}
    tokens: dict[tuple[str, int], Any] = {}
    for attn, variants in (("eager", ["eager"]), ("sdpa", ["math", "cudnn"])):
        loaded = load_model(spec, LoadConfig(precision="fp16", attn_implementation=attn))
        model, tok = loaded.model, loaded.tokenizer
        try:
            for variant in variants:
                ctx = contextlib.nullcontext if variant == "eager" else (lambda v=variant: _backend_ctx(v))
                for L in lengths:
                    batch = synthetic_batch(tok, L, 1, model.device)
                    with torch.inference_mode(), ctx():
                        logits[(variant, L)] = model(**batch, logits_to_keep=1).logits[0, -1].float().cpu()
                        out = model.generate(**batch, max_new_tokens=gen_tokens, min_new_tokens=gen_tokens,
                                             do_sample=False, pad_token_id=tok.pad_token_id)
                    tokens[(variant, L)] = out[0, L:].cpu()
                    del batch, out
                    cuda_cleanup()
        finally:
            unload(loaded)
            cuda_cleanup()
    results = []
    for L in lengths:
        ref_logits, ref_tokens = logits[("eager", L)], tokens[("eager", L)]
        for variant in ("math", "cudnn"):
            diff = (logits[(variant, L)] - ref_logits).abs()
            same = (tokens[(variant, L)] == ref_tokens)
            first_diverge = int((~same).nonzero()[0]) if (~same).any() else None
            results.append({
                "L": L, "variant": f"sdpa_{variant}", "reference": "eager",
                "last_logits_max_abs_diff": float(diff.max()),
                "last_logits_mean_abs_diff": float(diff.mean()),
                "argmax_equal": bool(logits[(variant, L)].argmax() == ref_logits.argmax()),
                "greedy_tokens_equal": int(same.sum()), "greedy_tokens_total": int(same.numel()),
                "first_divergence_index": first_diverge,
            })
            print(f"validate L={L} {variant:6} vs eager: max|dlogit|={results[-1]['last_logits_max_abs_diff']:.4f} "
                  f"tokens equal {results[-1]['greedy_tokens_equal']}/{gen_tokens}")
    return results


def main(argv: list[str] | None = None) -> int:
    import torch

    from llmlab.env import environment_snapshot
    from llmlab.preflight import capture

    parser = argparse.ArgumentParser(description="Phase 2D attention memory diagnostics")
    parser.add_argument("--out", required=True)
    parser.add_argument("--raw-lengths", default="1024,2048,4096")
    parser.add_argument("--model-lengths", default="1024,2048,4096")
    parser.add_argument("--skip-model", action="store_true")
    parser.add_argument("--extras-only", action="store_true",
                        help="only dispatch explanation and cuDNN numerical validation (separate JSON)")
    args = parser.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=args.extras_only)
    torch.empty(1, device="cuda")
    if args.extras_only:
        extras = {
            "kind": "diagnostic_exploratory",
            "environment": environment_snapshot(),
            "preflight": capture(),
            "dispatch": dispatch_explain(),
            "cudnn_validation": validate_cudnn([int(x) for x in args.model_lengths.split(",")]),
        }
        (out / "attention_probe_extras.json").write_text(json.dumps(extras, indent=2, default=str), encoding="utf-8")
        print(json.dumps(extras["dispatch"], indent=2))
        return 0
    report: dict[str, Any] = {
        "kind": "diagnostic_exploratory",
        "environment": environment_snapshot(),
        "preflight": capture(),
        "sdpa_flags_default": {
            "flash": torch.backends.cuda.flash_sdp_enabled(),
            "mem_efficient": torch.backends.cuda.mem_efficient_sdp_enabled(),
            "math": torch.backends.cuda.math_sdp_enabled(),
            "cudnn": getattr(torch.backends.cuda, "cudnn_sdp_enabled", lambda: None)(),
            "fp16_bf16_reduction_math_sdp_allowed": torch.backends.cuda.fp16_bf16_reduction_math_sdp_allowed(),
        },
    }
    report["raw"] = run_raw([int(x) for x in args.raw_lengths.split(",")])
    (out / "attention_probe.json").write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    if not args.skip_model:
        report["model"] = run_model([int(x) for x in args.model_lengths.split(",")])
    report["finished_preflight"] = capture()
    (out / "attention_probe.json").write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    print(f"wrote {out / 'attention_probe.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
