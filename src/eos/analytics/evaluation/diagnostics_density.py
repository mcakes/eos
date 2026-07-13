"""Model-property diagnostics for BivariateDensityForecast.

Includes both model-implied tail dependence (constant, derived from the
copula's closed-form methods) and empirical tail dependence estimated
from realised return pairs.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
from scipy.integrate import quad

from eos.analytics.copulas.base import BivariateCopula
from eos.analytics.density.pairwise import BivariateDensityForecast

_DEFAULT_QUANTILES = np.array(
    [0.01, 0.02, 0.03, 0.05, 0.08, 0.10, 0.15, 0.20, 0.30, 0.50]
)


def lower_tail_dep(forecast: BivariateDensityForecast) -> float:
    """Forward to the underlying copula. 0 for Gaussian, positive for t."""
    return forecast.copula.lower_tail_dependence()


def _validate_quantiles(quantiles: np.ndarray) -> np.ndarray:
    q = np.asarray(quantiles, dtype=float)
    if q.ndim != 1 or q.size == 0:
        raise ValueError(f"quantiles must be a non-empty 1-D array; got shape {q.shape}")
    if not np.all((q > 0.0) & (q <= 0.5)):
        raise ValueError(f"quantiles must lie in (0, 0.5]; got {q}")
    if not np.all(np.diff(q) > 0.0):
        raise ValueError(f"quantiles must be strictly increasing; got {q}")
    return q


def empirical_tail_dependence(
    x: np.ndarray, y: np.ndarray, *,
    quantiles: np.ndarray = _DEFAULT_QUANTILES,
) -> pd.DataFrame:
    """Empirical lower- and upper-tail dependence at each quantile.

    lambda_lower(q) = #{x_i <= x_(floor(qn)) and y_i <= y_(floor(qn))} / floor(qn)
    lambda_upper(q) = #{x_i >= x_(n-floor(qn)+1) and y_i >= y_(n-floor(qn)+1)} / floor(qn)
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if x.shape != y.shape:
        raise ValueError(
            f"x and y must have the same length; got {x.shape} and {y.shape}"
        )
    if x.ndim != 1:
        raise ValueError(f"x and y must be 1-D; got ndim={x.ndim}")
    if not (np.isfinite(x).all() and np.isfinite(y).all()):
        raise ValueError("x and y must be finite (no NaN or inf)")
    q = _validate_quantiles(quantiles)
    n = x.size
    min_required = math.ceil(1.0 / float(q.min()))
    if n < min_required:
        raise ValueError(
            f"need at least {min_required} observations for smallest quantile "
            f"{float(q.min())}; got {n}"
        )

    x_sorted = np.sort(x)
    y_sorted = np.sort(y)

    rows = []
    for qi in q:
        k = math.floor(qi * n)
        if k < 1:
            raise ValueError(
                f"quantile {qi} yields zero-sized tail bin for n={n}"
            )
        x_lo = float(x_sorted[k - 1])
        y_lo = float(y_sorted[k - 1])
        x_hi = float(x_sorted[n - k])
        y_hi = float(y_sorted[n - k])
        lower_count = int(np.sum((x <= x_lo) & (y <= y_lo)))
        upper_count = int(np.sum((x >= x_hi) & (y >= y_hi)))
        rows.append({
            "q": float(qi),
            "lambda_lower": lower_count / k,
            "lambda_upper": upper_count / k,
        })
    return pd.DataFrame(rows, columns=["q", "lambda_lower", "lambda_upper"])


def model_tail_dependence(
    copula: BivariateCopula,
    *,
    quantiles: np.ndarray = _DEFAULT_QUANTILES,
) -> pd.DataFrame:
    """Constant lambda_lower / lambda_upper from the copula, broadcast
    across `quantiles`. Same schema as `empirical_tail_dependence` so the
    two can be plotted on the same axes.

    Note what this is and is not. lambda is the *limit* as q -> 0, so this is a
    horizontal asymptote, not a prediction of the empirical curve at any given
    q. The empirical curve approaches it from above, often slowly — a Gaussian
    copula with rho=0.6 has lambda=0 but still shows an empirical lambda_hat of
    ~0.19 at q=0.01. Comparing the two at a finite q therefore compares
    different quantities. `model_joint_exceedance` is the like-for-like
    counterpart.
    """
    q = _validate_quantiles(quantiles)
    lam_l = float(copula.lower_tail_dependence())
    lam_u = float(copula.upper_tail_dependence())
    return pd.DataFrame({
        "q": q,
        "lambda_lower": np.full(q.shape, lam_l),
        "lambda_upper": np.full(q.shape, lam_u),
    })


def model_joint_exceedance(
    copula: BivariateCopula,
    *,
    quantiles: np.ndarray = _DEFAULT_QUANTILES,
) -> pd.DataFrame:
    """Model-implied P(V <= q | U <= q) and P(V > 1-q | U > 1-q) at each q.

    This is the finite-threshold quantity `empirical_tail_dependence` estimates
    from data, so the two *are* directly comparable at every q — which
    `model_tail_dependence` (an asymptote) is not. It is also comparable across
    families, which a per-family Monte Carlo estimate at a private default
    threshold is not.

    Computed exactly, by quadrature of the copula's own h-function:

        C(q, q)             = int_0^q      h(q | s)       ds
        P(U>1-q, V>1-q)     = int_{1-q}^1  [1 - h(1-q|s)] ds

    and each divided by q. No sampling, so no seed and no Monte Carlo error.
    The upper integral is written as int[1 - h] rather than the textbook
    1 - 2u + C(u, u) because the latter subtracts two quantities that both tend
    to 1 and loses the signal to cancellation for small q.

    Requires a working h-function, so it does not support `SkewTCopula` (whose
    density is not a copula density — see `skew_t.py`).
    """
    q = _validate_quantiles(quantiles)

    def _h(u: float, s: float) -> float:
        return float(copula.h_func(np.array([u]), np.array([s]), given="b")[0])

    lower, upper = [], []
    for qi in q:
        qf = float(qi)
        hi = 1.0 - qf
        # Bind qf/hi as defaults: quad consumes each lambda immediately, but a
        # late-binding closure over the loop variable is a trap either way.
        joint_lo, _ = quad(lambda s, u=qf: _h(u, s), 0.0, qf, limit=200)
        joint_hi, _ = quad(lambda s, u=hi: 1.0 - _h(u, s), hi, 1.0, limit=200)
        lower.append(joint_lo / qf)
        upper.append(joint_hi / qf)

    return pd.DataFrame({
        "q": q,
        "lambda_lower": np.asarray(lower, dtype=float),
        "lambda_upper": np.asarray(upper, dtype=float),
    })
