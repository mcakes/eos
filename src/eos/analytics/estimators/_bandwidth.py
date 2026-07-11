"""BNHLS-optimal bandwidth selection for realized kernel covariance.

Estimates noise variance and integrated quarticity from the data; applies
the BNHLS 2008 §3 closed-form formula for the optimal H. For aligned
low-frequency data with negligible noise, H tends toward 0 (kernel
collapses to sample cov) — that's correct behaviour at low frequency.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

# Parzen-specific constant from BNHLS 2008
_PARZEN_C_STAR = 3.5134


@dataclass(frozen=True)
class _BandwidthResult:
    H: int
    noise_variance: float
    integrated_quarticity: float


def optimal_bandwidth(returns: pd.DataFrame) -> _BandwidthResult:
    """Compute BNHLS-optimal bandwidth for the Parzen kernel.

    Returns the rounded-up integer H plus diagnostics (noise variance ω̂²
    and integrated quarticity IQ) so tests and notebooks can sanity-check.
    """
    arr = returns.to_numpy(dtype=float)
    n = arr.shape[0]
    if n < 2:
        return _BandwidthResult(H=0, noise_variance=0.0, integrated_quarticity=0.0)

    # ω̂²: per-series, -lag-1 autocovariance of returns; clip negative at 0;
    # average across series.
    cross = np.einsum("tj,tj->j", arr[1:], arr[:-1]) / (n - 1)
    omega_sq_per_series = np.maximum(-cross, 0.0)
    omega_sq = float(omega_sq_per_series.mean())

    # IQ: realized quarticity, averaged across series.
    iq_per_series = (n / 3.0) * np.sum(arr**4, axis=0)
    iq = float(iq_per_series.mean())

    if iq <= 0:
        # Degenerate signal — no quarticity to scale by; fall back to H=0.
        return _BandwidthResult(
            H=0, noise_variance=omega_sq, integrated_quarticity=iq,
        )

    # Noise-to-signal ratio per BNHLS 2008 §3: ξ² = ω² / √(IQ/n).
    # The /n inside the sqrt makes ξ² dimensionless / sample-size invariant.
    # Cap H* at n-1 so the kernel always has at least one usable lag pair
    # available (and so we never emit an H that the function-level guard
    # `bandwidth >= n` would reject).
    xi_sq = omega_sq / math.sqrt(iq / n)

    # H* = ceil(c* · ξ^(4/5) · n^(3/5))
    h_star_float = _PARZEN_C_STAR * (xi_sq ** (2.0 / 5.0)) * (n ** (3.0 / 5.0))
    h_star = max(0, min(math.ceil(h_star_float), n - 1))

    return _BandwidthResult(
        H=h_star, noise_variance=omega_sq, integrated_quarticity=iq,
    )
