"""Univariate GARCH(1,1) helpers for pair-copula forecasters.

Wraps `fit_garch_marginal` (already univariate; reused as-is) and adds a
one-step variance filter (`step_variance`) so a pair forecaster can iterate
the conditional variance forward through observed test data without going
through the full DCC machinery.
"""
from __future__ import annotations

import pandas as pd

from eos.analytics.estimators._garch_marginals import (
    _MarginalFit as _GARCHMarginalFit,
)
from eos.analytics.estimators._garch_marginals import (
    fit_garch_marginal,
)


def fit_univariate_garch(
    returns: pd.Series, *, symbol: str,
) -> _GARCHMarginalFit:
    """Fit GARCH(1,1) with Gaussian innovations. Thin re-export."""
    return fit_garch_marginal(returns, symbol=symbol)


def step_variance(
    *,
    h_prev: float,
    eps_prev: float,
    omega: float,
    alpha: float,
    beta: float,
) -> float:
    """One-step GARCH(1,1) variance update: h_t = omega + alpha*eps_{t-1}^2
    + beta*h_{t-1}."""
    if h_prev < 0:
        raise ValueError(f"h_prev must be non-negative; got {h_prev}")
    return omega + alpha * eps_prev * eps_prev + beta * h_prev
