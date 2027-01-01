"""Descriptive and inferential statistics with explicit sample-size gates.

Only NumPy is required. Percentiles and confidence intervals are returned as
``None`` when the sample is too small to support them, so a summary table
never shows a p95 based on three observations.

Gates (documented in docs/experimental_protocol.md):

* t-based 95% CI of the mean: n >= 3
* p90: n >= 10.  p95: n >= 20.
* percentile bootstrap CI: n >= 10
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np

# Two-sided 95% Student-t critical values, df = 1..30.
_T975 = [
    12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306, 2.262, 2.228,
    2.201, 2.179, 2.160, 2.145, 2.131, 2.120, 2.110, 2.101, 2.093, 2.086,
    2.080, 2.074, 2.069, 2.064, 2.060, 2.056, 2.052, 2.048, 2.045, 2.042,
]
_T975_TAIL = [(40, 2.021), (60, 2.000), (120, 1.980), (math.inf, 1.960)]

MIN_N_CI = 3
MIN_N_P90 = 10
MIN_N_P95 = 20
MIN_N_BOOTSTRAP = 10


def t_critical_975(df: int) -> float:
    """Two-sided 95% t critical value (table + interpolation in 1/df)."""
    if df < 1:
        raise ValueError("df must be >= 1")
    if df <= 30:
        return _T975[df - 1]
    lo_df, lo_t = 30, _T975[-1]
    for hi_df, hi_t in _T975_TAIL:
        if df <= hi_df:
            if math.isinf(hi_df):
                w = (1 / lo_df - 1 / df) / (1 / lo_df)
            else:
                w = (1 / lo_df - 1 / df) / (1 / lo_df - 1 / hi_df)
            return lo_t + w * (hi_t - lo_t)
        lo_df, lo_t = hi_df, hi_t
    return 1.960


def _clean(values: Sequence[float | None]) -> np.ndarray:
    arr = np.asarray([v for v in values if v is not None], dtype=float)
    return arr[np.isfinite(arr)]


def describe(values: Sequence[float | None]) -> dict[str, Any]:
    """Summary statistics with sample-size gates.

    Returns n, mean, std (ddof=1), cv_pct, min, p50, p90, p95, max, and a
    t-based 95% CI of the mean. Gated fields are ``None`` when n is too small.
    """
    x = _clean(values)
    n = int(x.size)
    out: dict[str, Any] = {
        "n": n,
        "mean": None,
        "std": None,
        "cv_pct": None,
        "min": None,
        "p50": None,
        "p90": None,
        "p95": None,
        "max": None,
        "ci95_low": None,
        "ci95_high": None,
    }
    if n == 0:
        return out
    mean = float(x.mean())
    out.update(mean=mean, min=float(x.min()), max=float(x.max()), p50=float(np.percentile(x, 50)))
    if n >= 2:
        std = float(x.std(ddof=1))
        out["std"] = std
        out["cv_pct"] = std / mean * 100.0 if mean else None
    if n >= MIN_N_CI:
        half = t_critical_975(n - 1) * out["std"] / math.sqrt(n)
        out["ci95_low"], out["ci95_high"] = mean - half, mean + half
    if n >= MIN_N_P90:
        out["p90"] = float(np.percentile(x, 90))
    if n >= MIN_N_P95:
        out["p95"] = float(np.percentile(x, 95))
    return out


def bootstrap_ci(
    values: Sequence[float],
    statistic: Callable[[np.ndarray], float] = np.mean,
    n_resamples: int = 10_000,
    confidence: float = 0.95,
    seed: int = 0,
) -> tuple[float, float] | None:
    """Percentile bootstrap CI. Returns ``None`` when n < MIN_N_BOOTSTRAP."""
    x = _clean(values)
    if x.size < MIN_N_BOOTSTRAP:
        return None
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, x.size, size=(n_resamples, x.size))
    stats = np.apply_along_axis(statistic, 1, x[idx])
    alpha = (1 - confidence) / 2
    return float(np.quantile(stats, alpha)), float(np.quantile(stats, 1 - alpha))


def mcnemar_exact(b: int, c: int) -> float:
    """Exact two-sided McNemar p-value from discordant counts ``b`` and ``c``."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2**n
    return min(1.0, 2 * tail)


def paired_permutation_test(
    a: Sequence[float],
    b: Sequence[float],
    n_resamples: int = 20_000,
    seed: int = 0,
) -> dict[str, float]:
    """Two-sided sign-flip permutation test on paired differences ``a - b``.

    Returns the mean difference, Cohen's d_z (mean diff / sd of diffs) and a
    Monte-Carlo p-value with the +1 correction (never exactly zero).
    """
    x, y = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if x.shape != y.shape or x.size < 2:
        raise ValueError("need two equal-length samples with n >= 2")
    d = x - y
    observed = abs(d.mean())
    rng = np.random.default_rng(seed)
    signs = rng.choice([-1.0, 1.0], size=(n_resamples, d.size))
    null = np.abs((signs * d).mean(axis=1))
    p = (np.sum(null >= observed - 1e-12) + 1) / (n_resamples + 1)
    sd = d.std(ddof=1)
    return {
        "n_pairs": int(d.size),
        "mean_difference": float(d.mean()),
        "cohens_dz": float(d.mean() / sd) if sd > 0 else float("nan"),
        "p_value": float(p),
    }


def holm_bonferroni(p_values: Sequence[float]) -> list[float]:
    """Holm step-down adjusted p-values (same order as input)."""
    m = len(p_values)
    order = sorted(range(m), key=lambda i: p_values[i])
    adjusted = [0.0] * m
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p_values[i]))
        adjusted[i] = running
    return adjusted
