"""Block bootstrap uncertainty and labels (spec §4.8)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .risk import ledoit_wolf_batch

_ORDER = ["low", "medium", "high"]


def block_bootstrap_indices(T: int, B: int, block_len: int, seed: int) -> np.ndarray:
    """Moving-block bootstrap row indices, shape (B, T)."""
    rng = np.random.default_rng(seed)
    L = max(1, min(block_len, T))
    n_blocks = int(np.ceil(T / L))
    starts = rng.integers(0, T - L + 1, size=(B, n_blocks))
    idx = (starts[:, :, None] + np.arange(L)[None, None, :]).reshape(B, -1)[:, :T]
    return idx


def block_bootstrap(returns: pd.DataFrame, weights_before: pd.Series, weights_after: pd.Series,
                    B: int = 1000, block_len: int = 5, seed: int = 42, ci: float = 0.90,
                    periods: int = 252, chunk: int = 250) -> dict:
    """σ_before, σ_after and Δσ on the SAME resamples; returns point estimate + CI.

    returns: aligned daily log returns (no NaN) containing every symbol in either portfolio.
    Point estimate = Ledoit-Wolf on the full sample; CI = quantiles of the bootstrap.
    """
    cols = list(returns.columns)
    wb = weights_before.reindex(cols).fillna(0.0).values
    wa = weights_after.reindex(cols).fillna(0.0).values
    X = returns.values.astype(float)
    T = X.shape[0]
    full = ledoit_wolf_batch(X)
    est_b = float(np.sqrt(wb @ full @ wb * periods))
    est_a = float(np.sqrt(wa @ full @ wa * periods))
    idx = block_bootstrap_indices(T, B, block_len, seed)
    sb, sa = np.empty(B), np.empty(B)
    for i in range(0, B, chunk):
        covs = ledoit_wolf_batch(X[idx[i:i + chunk]])
        sb[i:i + chunk] = np.sqrt(np.einsum("i,bij,j->b", wb, covs, wb) * periods)
        sa[i:i + chunk] = np.sqrt(np.einsum("i,bij,j->b", wa, covs, wa) * periods)
    d = sa - sb
    lo_q, hi_q = (1 - ci) / 2, 1 - (1 - ci) / 2

    def band(est, arr):
        return {"est": est, "lo": float(np.quantile(arr, lo_q)), "hi": float(np.quantile(arr, hi_q))}

    return {
        "sigma_before": band(est_b, sb),
        "sigma_after": band(est_a, sa),
        "delta": band(est_a - est_b, d),
        "B": B, "block_len": block_len, "seed": seed, "ci": ci, "n_days": T,
    }


def relative_width(band: dict) -> float:
    return (band["hi"] - band["lo"]) / band["est"] if band["est"] > 0 else float("inf")


def confidence_label(rel_width: float, thresholds=(0.20, 0.40)) -> str:
    lo, hi = thresholds
    if rel_width < lo:
        return "high"
    if rel_width <= hi:
        return "medium"
    return "low"


def cap_confidence(label: str, history_level: str) -> str:
    """Short history (spec §3.7): 'limited' caps confidence at medium."""
    if history_level == "limited" and _ORDER.index(label) > _ORDER.index("medium"):
        return "medium"
    return label


def impact_label(dsigma_pct: float, thresholds=(0.05, 0.10)) -> str:
    """Relative risk change |Δσ%|: <5% low, 5-10% medium, >10% high."""
    a = abs(dsigma_pct)
    lo, hi = thresholds
    if a < lo:
        return "low"
    if a <= hi:
        return "medium"
    return "high"
