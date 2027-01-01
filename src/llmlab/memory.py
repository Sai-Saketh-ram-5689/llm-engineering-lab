"""Analytical memory estimation and CUDA cleanup helpers.

The weight-memory model follows how Hugging Face + bitsandbytes actually
quantize a causal LM: ``nn.Linear`` layers in the decoder are quantized, but
the input embedding and the (possibly tied) LM head stay in the compute
dtype. Per-block quantization constants add a small overhead:

* NF4: one FP32 absmax per 64-weight block -> 4/64 = 0.0625 B/param
* NF4 + double quantization: 8-bit absmax per block plus one FP32 constant
  per 256 blocks -> 1/64 + 4/(64*256) ~= 0.0159 B/param
* LLM.int8: one byte per weight (row-wise FP32 scales are negligible)

``tests/test_memory.py`` checks this model against the historical measured
allocations in ``results/quantization_*_full_memory.csv``.

Estimates are for planning only. Measured values always take precedence.
"""

from __future__ import annotations

import gc
from dataclasses import dataclass

from llmlab.registry import ModelSpec

MIB = 2**20

DTYPE_BYTES: dict[str, float] = {
    "fp32": 4.0,
    "fp16": 2.0,
    "bf16": 2.0,
}

# Bytes per quantized (non-embedding) parameter, including block constants.
QUANT_BYTES: dict[str, float] = {
    "none": float("nan"),  # use compute dtype
    "int8": 1.0,
    "nf4": 0.5 + 4.0 / 64.0,
    "nf4_double": 0.5 + 1.0 / 64.0 + 4.0 / (64.0 * 256.0),
    "fp4": 0.5 + 4.0 / 64.0,
}


@dataclass(frozen=True)
class MemoryEstimate:
    """Planning estimate for one model/precision/workload combination."""

    weights_mib: float
    kv_cache_mib: float
    activation_allowance_mib: float
    total_mib: float
    available_mib: float | None
    verdict: str  # "fits" | "tight" | "exceeds" | "unknown"
    notes: str


def estimate_weight_bytes(spec: ModelSpec, precision: str, quantization: str = "none") -> float:
    """Estimate resident weight bytes for a loaded model.

    Args:
        spec: Registry entry for the model.
        precision: Compute dtype (``fp32``, ``fp16`` or ``bf16``).
        quantization: ``none``, ``int8``, ``nf4``, ``nf4_double`` or ``fp4``.
    """
    if precision not in DTYPE_BYTES:
        raise ValueError(f"Unknown precision {precision!r}")
    if quantization not in QUANT_BYTES:
        raise ValueError(f"Unknown quantization {quantization!r}")

    compute_bytes = DTYPE_BYTES[precision]
    if quantization == "none":
        return spec.parameters * compute_bytes

    embedding = spec.embedding_parameters()
    if embedding is None:
        # Without architecture data, assume everything is quantized (lower bound).
        embedding = 0
    quantizable = max(spec.parameters - embedding, 0)
    return embedding * compute_bytes + quantizable * QUANT_BYTES[quantization]


def estimate_kv_cache_bytes(
    spec: ModelSpec,
    context_tokens: int,
    batch_size: int = 1,
    kv_dtype_bytes: float = 2.0,
) -> float | None:
    """Theoretical KV-cache size for ``context_tokens`` total tokens per sequence."""
    per_token = spec.kv_bytes_per_token(kv_dtype_bytes)
    if per_token is None:
        return None
    return per_token * context_tokens * batch_size


def estimate_fit(
    spec: ModelSpec,
    precision: str,
    quantization: str,
    context_tokens: int,
    batch_size: int = 1,
    available_mib: float | None = None,
    activation_fraction: float = 0.15,
    activation_floor_mib: float = 256.0,
) -> MemoryEstimate:
    """Estimate whether a configuration fits into ``available_mib``.

    The activation allowance is a heuristic, not a model. Historical
    measurements (``results/context_scaling_full.csv``) show prefill activation
    memory can exceed the KV cache by more than an order of magnitude at
    long context, so treat "tight" as "will probably fail at long context".
    """
    weights = estimate_weight_bytes(spec, precision, quantization) / MIB
    kv_bytes = estimate_kv_cache_bytes(
        spec, context_tokens, batch_size, DTYPE_BYTES.get(precision, 2.0)
    )
    kv = kv_bytes / MIB if kv_bytes is not None else float("nan")
    allowance = max(activation_floor_mib, activation_fraction * weights)
    total = weights + (kv if kv == kv else 0.0) + allowance

    notes = []
    if kv_bytes is None:
        notes.append("architecture unknown: KV cache not estimated")
    if quantization != "none" and spec.embedding_parameters() is None:
        notes.append("embedding size unknown: quantized estimate is a lower bound")

    if available_mib is None:
        verdict = "unknown"
    elif total > available_mib:
        verdict = "exceeds"
    elif total > 0.9 * available_mib:
        verdict = "tight"
    else:
        verdict = "fits"

    return MemoryEstimate(
        weights_mib=round(weights, 1),
        kv_cache_mib=round(kv, 1) if kv == kv else float("nan"),
        activation_allowance_mib=round(allowance, 1),
        total_mib=round(total, 1),
        available_mib=available_mib,
        verdict=verdict,
        notes="; ".join(notes),
    )


def cuda_cleanup() -> None:
    """Release cached CUDA memory. Safe to call without CUDA."""
    gc.collect()
    try:
        import torch
    except ImportError:
        return
    if torch.cuda.is_available():
        try:
            torch.cuda.synchronize()
        except RuntimeError:
            # A failed kernel (e.g. after OOM) can make synchronize raise.
            pass
        torch.cuda.empty_cache()
        try:
            torch.cuda.reset_peak_memory_stats()
        except RuntimeError:
            pass


def is_oom_error(error: BaseException) -> bool:
    """True for CUDA/CPU out-of-memory errors raised by PyTorch."""
    try:
        import torch

        if isinstance(error, torch.cuda.OutOfMemoryError):
            return True
    except ImportError:
        pass
    message = str(error).lower()
    return "out of memory" in message or "cuda error: out of memory" in message
