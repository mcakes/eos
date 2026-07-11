"""Per-instrument GARCH(1,1) Gaussian marginal wrapper around `arch`."""
from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd
from arch.univariate import GARCH, ConstantMean, Normal

from eos.analytics.estimators.exceptions import MarginalGARCHFitFailed


@dataclass(frozen=True)
class GARCHParams:
    mu: float
    omega: float
    alpha_g: float
    beta_g: float


@dataclass(frozen=True)
class _MarginalFit:
    params: GARCHParams
    std_residuals: np.ndarray         # shape (T,)
    conditional_variance: np.ndarray  # shape (T,)


def fit_garch_marginal(returns: pd.Series, *, symbol: str) -> _MarginalFit:
    """Fit GARCH(1,1) with a constant mean and Gaussian innovations using
    `arch`. Returns the fitted parameters plus per-observation standardised
    residuals and conditional variance."""
    if returns.empty:
        raise MarginalGARCHFitFailed(symbol=symbol, message="returns are empty")
    arr = returns.to_numpy(dtype=float)
    if not np.isfinite(arr).all():
        raise MarginalGARCHFitFailed(
            symbol=symbol, message="returns contain non-finite values"
        )
    if np.allclose(arr, arr[0]):
        raise MarginalGARCHFitFailed(
            symbol=symbol, message="returns are constant; GARCH non-identified"
        )

    model = ConstantMean(arr)
    model.volatility = GARCH(p=1, q=1)
    model.distribution = Normal()
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = model.fit(disp="off", show_warning=False)
    except Exception as exc:
        raise MarginalGARCHFitFailed(symbol=symbol, message=str(exc)) from exc

    params = res.params
    fit_params = GARCHParams(
        mu=float(params.get("mu", 0.0)),
        omega=float(params["omega"]),
        alpha_g=float(params["alpha[1]"]),
        beta_g=float(params["beta[1]"]),
    )
    std_resid = np.asarray(res.std_resid, dtype=float)
    cond_var = np.asarray(res.conditional_volatility, dtype=float) ** 2
    return _MarginalFit(
        params=fit_params,
        std_residuals=std_resid,
        conditional_variance=cond_var,
    )
