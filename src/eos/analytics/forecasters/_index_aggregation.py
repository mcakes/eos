"""Pure-math aggregation of a constituent covariance to an index covariance:
Σ_K = W.T @ Σ_N @ W."""
from __future__ import annotations

import numpy as np


def aggregate_to_index_cov(
    sigma_n: np.ndarray,
    weights: np.ndarray,
) -> np.ndarray:
    """Σ_K = W.T @ Σ_N @ W.

    Args:
        sigma_n: (N, N) constituent covariance (must be square).
        weights: (N, K) weights, one column per index. Each column should sum
            to 1.0 (not enforced here — that's the caller's contract).

    Returns:
        (K, K) index covariance.

    Raises:
        ValueError on shape mismatch, non-square sigma_n, all-zero weight
        column, or non-finite values.
    """
    if sigma_n.ndim != 2 or sigma_n.shape[0] != sigma_n.shape[1]:
        raise ValueError(
            f"sigma_n must be square; got shape {sigma_n.shape}"
        )
    if weights.ndim != 2 or weights.shape[0] != sigma_n.shape[0]:
        raise ValueError(
            f"weights shape {weights.shape} incompatible with "
            f"sigma_n shape {sigma_n.shape}"
        )
    if not np.isfinite(sigma_n).all() or not np.isfinite(weights).all():
        raise ValueError("inputs contain non-finite values")
    col_sums = np.abs(weights).sum(axis=0)
    if (col_sums == 0.0).any():
        raise ValueError(
            "weights has an all-zero column (index has no constituents)"
        )
    out: np.ndarray = weights.T @ sigma_n @ weights
    out = 0.5 * (out + out.T)
    return out
