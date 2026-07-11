"""Probability-integral-transform helpers shared by copula fitters."""
from __future__ import annotations

from functools import lru_cache
from typing import TYPE_CHECKING

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.stats import norm
from scipy.stats import t as student_t

if TYPE_CHECKING:
    from eos.analytics.copulas.nmvm import MVMixingDistribution

PIT_EPS = 1e-8


def validate_pit(u: np.ndarray, name: str) -> np.ndarray:
    """Ensure values lie strictly in (0, 1); return as float array."""
    arr = np.asarray(u, dtype=float)
    if arr.ndim != 1:
        raise ValueError(f"{name} must be 1-D; got shape {arr.shape}")
    if not np.isfinite(arr).all():
        raise ValueError(f"{name} contains non-finite values")
    if (arr <= 0.0).any() or (arr >= 1.0).any():
        raise ValueError(f"{name} must lie in (0, 1) strictly")
    return arr


def clamp_pit(u: np.ndarray) -> np.ndarray:
    """Clamp to (PIT_EPS, 1 - PIT_EPS) for safe Phi^{-1} / t_nu^{-1}."""
    return np.clip(np.asarray(u, dtype=float), PIT_EPS, 1.0 - PIT_EPS)


def psi_gaussian(u: np.ndarray, v: np.ndarray) -> np.ndarray:
    return norm.ppf(clamp_pit(u)) * norm.ppf(clamp_pit(v))


def psi_student_t(u: np.ndarray, v: np.ndarray, df: float) -> np.ndarray:
    return student_t.ppf(clamp_pit(u), df) * student_t.ppf(clamp_pit(v), df)


def psi_clayton(u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Generic linear-co-movement innovation reused for the Clayton recursion.

    Identical to psi_gaussian — Phi^{-1}(u) * Phi^{-1}(v) — chosen for
    simplicity and parameter-independence (doesn't depend on theta).
    More principled score-based innovations are deferred to a follow-up.
    """
    return psi_gaussian(u, v)


def psi_skew_t(
    u: np.ndarray, v: np.ndarray,
    alpha_a: float, alpha_b: float, df: float,
) -> np.ndarray:
    """psi_skew_t(u, v) = F_st1^-1(u; alpha_a, df) * F_st1^-1(v; alpha_b, df).

    Mirrors psi_student_t but uses the univariate AC skew-t quantile.
    The lazy import avoids a circular import (skew_t.py imports from _pit.py).
    """
    from eos.analytics.copulas.skew_t import _skew_t_ppf_univariate
    u_c = clamp_pit(u)
    v_c = clamp_pit(v)
    out = np.empty_like(u_c)
    for i in range(len(u_c)):
        out[i] = (
            _skew_t_ppf_univariate(float(u_c[i]), alpha_a, df)
            * _skew_t_ppf_univariate(float(v_c[i]), alpha_b, df)
        )
    return out


def psi_nmvm(
    x: np.ndarray,
    gamma_j: float,
    mixing: MVMixingDistribution,
) -> np.ndarray:
    """Per-leg marginal CDF of an NMVM model variable.

    F_{γ_j, W}(x) = Σ_k π_k · Φ((x − γ_j w_k) / √w_k).

    Closed form; strictly increasing in x; vectorised over x.
    """
    x_arr = np.asarray(x, dtype=float)
    w = mixing.w_values
    pi = mixing.pi_values
    sqrt_w = np.sqrt(w)
    # Broadcast: x_arr shape (...,) and w shape (m,) → (..., m).
    z = (x_arr[..., None] - gamma_j * w) / sqrt_w
    cdf_per_state = norm.cdf(z)
    out = (pi * cdf_per_state).sum(axis=-1)
    return out


_NMVM_PPF_GRID_SIZE = 1024
_NMVM_PPF_TAIL_PROB = 1e-8


@lru_cache(maxsize=256)
def _nmvm_marginal_ppf_spline(
    gamma_j: float, mixing_signature: tuple[tuple[float, ...], tuple[float, ...]],
) -> CubicSpline:
    """Cached inverse-CDF spline for F_{γ_j, W}.

    Cache key is `(gamma_j, mixing.signature())`. Rebuilt only when γ moves
    or the mixing distribution changes. Grid covers F(x) ∈ [eps, 1 − eps]
    with 1024 points seeded from a pilot grid in x-space spanning roughly
    ±6·max(√w_k) · (1 + |γ_j|), then refined by a single Newton step to
    align grid points with target quantiles.
    """
    from eos.analytics.copulas.nmvm import MVMixingDistribution
    w_tuple, pi_tuple = mixing_signature
    mixing = MVMixingDistribution(
        w_values=np.array(w_tuple, dtype=float),
        pi_values=np.array(pi_tuple, dtype=float),
    )
    # Pilot grid wide enough for the heaviest tail.
    w_max = float(np.max(mixing.w_values))
    half_width = 6.0 * np.sqrt(w_max) * (1.0 + abs(gamma_j))
    x_pilot = np.linspace(-half_width, half_width, _NMVM_PPF_GRID_SIZE * 4)
    cdf_pilot = psi_nmvm(x_pilot, gamma_j=gamma_j, mixing=mixing)
    # Targets evenly in CDF space (avoids extrapolation past pilot range).
    u_targets = np.linspace(
        _NMVM_PPF_TAIL_PROB, 1.0 - _NMVM_PPF_TAIL_PROB, _NMVM_PPF_GRID_SIZE,
    )
    # Inverse-interpolate to get matching x values.
    x_targets = np.interp(u_targets, cdf_pilot, x_pilot)
    # One Newton refinement to tighten the grid.
    cdf_at_x = psi_nmvm(x_targets, gamma_j=gamma_j, mixing=mixing)
    # Density f(x) for the Newton step:
    w = mixing.w_values
    pi = mixing.pi_values
    sqrt_w = np.sqrt(w)
    z = (x_targets[..., None] - gamma_j * w) / sqrt_w
    pdf_at_x = (pi * norm.pdf(z) / sqrt_w).sum(axis=-1)
    x_targets = x_targets - (cdf_at_x - u_targets) / np.maximum(pdf_at_x, 1e-12)
    # Build the inverse spline (CDF → x).
    return CubicSpline(u_targets, x_targets, extrapolate=False)


def nmvm_ppf(
    u: np.ndarray, gamma_j: float, mixing: MVMixingDistribution,
) -> np.ndarray:
    """Inverse marginal CDF F_{γ_j, W}^{-1}(u). Uses the cached spline."""
    u_arr = np.asarray(u, dtype=float)
    u_clamped = clamp_pit(u_arr)
    spline = _nmvm_marginal_ppf_spline(float(gamma_j), mixing.signature())
    return np.asarray(spline(u_clamped))
