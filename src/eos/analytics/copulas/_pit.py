"""Probability-integral-transform helpers shared by copula fitters."""
from __future__ import annotations

from functools import lru_cache
from typing import TYPE_CHECKING

import numpy as np
from scipy.interpolate import PchipInterpolator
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


# Bisection to machine precision on the bracket below; 200 iterations is far
# more than float64 needs and costs nothing (it is vectorised over all knots,
# and the whole spline is built once per (gamma, mixing) and cached).
_NMVM_PPF_BISECT_ITERS = 200

# Sigma multiples to bracket the quantile of any mixture component. The 1e-8
# tail probability needs 5.61 sigma; 10 leaves ample headroom.
_NMVM_PPF_BRACKET_SIGMAS = 10.0


@lru_cache(maxsize=256)
def _nmvm_marginal_ppf_spline(
    gamma_j: float, mixing_signature: tuple[tuple[float, ...], tuple[float, ...]],
) -> PchipInterpolator:
    """Cached inverse-CDF interpolator for F_{γ_j, W}.

    Cache key is `(gamma_j, mixing.signature())`. Rebuilt only when γ moves or
    the mixing distribution changes.

    Knots are solved, not interpolated. The previous implementation built them
    with `np.interp(u_targets, cdf_pilot, x_pilot)` against a CDF evaluated on
    an x-space pilot grid — but in the tails `cdf_pilot` saturates to exactly
    1.0 over many consecutive x, so `np.interp` was inverting a table that is
    not strictly increasing. The resulting PPF went flat, and in places
    *decreasing*: F⁻¹(0.997788) and F⁻¹(0.998648) both returned ≈2.8714. That
    is a non-monotone quantile function, and it put ~6e-4 of error into every
    NMVM density evaluation in the tails and made the conditional inverse
    (h_inv) ambiguous exactly where tail risk lives.

    F_{γ_j,W}(x) = Σ_k π_k Φ((x − γ_j w_k)/√w_k) is smooth and strictly
    increasing, so each knot can simply be solved for. Vectorised bisection
    over the whole knot grid at once gets them to machine precision.

    Knots are spaced evenly in *normal* space (z = Φ⁻¹(u)), not in u. A grid
    uniform in u wastes almost all its resolution on the body: with 1024 knots
    the first cell spans u ∈ (1e-8, 1e-3), so the entire lower tail — every
    quantile a risk number depends on — lives inside a single interpolation
    cell. In z-space the tails get their fair share of knots, and because the
    marginal is a mixture of normals, x is close to *linear* in z, which is
    the easiest possible thing to interpolate. (Luján's Algorithm 2.2 grids
    its collocation points the same way, for the same reason.)

    Interpolation is PCHIP rather than a cubic spline: a cubic spline can
    overshoot between knots, and a quantile function that is not monotone is
    not a quantile function. PCHIP preserves monotonicity by construction.
    """
    from eos.analytics.copulas.nmvm import MVMixingDistribution
    w_tuple, pi_tuple = mixing_signature
    mixing = MVMixingDistribution(
        w_values=np.array(w_tuple, dtype=float),
        pi_values=np.array(pi_tuple, dtype=float),
    )
    z_knots = np.linspace(
        float(norm.ppf(_NMVM_PPF_TAIL_PROB)),
        float(norm.ppf(1.0 - _NMVM_PPF_TAIL_PROB)),
        _NMVM_PPF_GRID_SIZE,
    )
    u_targets = norm.cdf(z_knots)

    # Bracket every component's tail: component k is N(γ_j w_k, w_k).
    w = mixing.w_values
    sqrt_w = np.sqrt(w)
    centres = gamma_j * w
    spread = _NMVM_PPF_BRACKET_SIGMAS * sqrt_w
    lo = np.full(u_targets.shape, float(np.min(centres - spread)))
    hi = np.full(u_targets.shape, float(np.max(centres + spread)))

    for _ in range(_NMVM_PPF_BISECT_ITERS):
        mid = 0.5 * (lo + hi)
        undershoots = psi_nmvm(mid, gamma_j=gamma_j, mixing=mixing) < u_targets
        lo = np.where(undershoots, mid, lo)
        hi = np.where(undershoots, hi, mid)
    x_targets = 0.5 * (lo + hi)

    # Interpolate x against z; nmvm_ppf maps u → z → x.
    return PchipInterpolator(z_knots, x_targets, extrapolate=False)


def nmvm_ppf(
    u: np.ndarray, gamma_j: float, mixing: MVMixingDistribution,
) -> np.ndarray:
    """Inverse marginal CDF F_{γ_j, W}^{-1}(u). Uses the cached interpolator,
    which is built against z = Φ⁻¹(u) rather than u — so map through Φ⁻¹ here
    as well. PIT_EPS matches the interpolator's knot range, so the clamp keeps
    us inside it and `extrapolate=False` never fires."""
    u_arr = np.asarray(u, dtype=float)
    u_clamped = clamp_pit(u_arr)
    spline = _nmvm_marginal_ppf_spline(float(gamma_j), mixing.signature())
    return np.asarray(spline(norm.ppf(u_clamped)))
