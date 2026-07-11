"""Model-property diagnostics for BivariateDensityForecast.

Includes both model-implied tail dependence (constant, derived from the
copula's closed-form methods) and empirical tail dependence estimated
from realised return pairs.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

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
    two can be plotted on the same axes."""
    q = _validate_quantiles(quantiles)
    lam_l = float(copula.lower_tail_dependence())
    lam_u = float(copula.upper_tail_dependence())
    return pd.DataFrame({
        "q": q,
        "lambda_lower": np.full(q.shape, lam_l),
        "lambda_upper": np.full(q.shape, lam_u),
    })
