"""Two-step DCC-GARCH(1,1) Gaussian estimator with cDCC correction
(Aielli 2013) and correlation targeting on the standardised residuals."""
from __future__ import annotations

import logging
from collections.abc import Hashable
from dataclasses import dataclass

import numpy as np
import pandas as pd

from eos.analytics.estimators._cdcc_optimizer import optimize_cdcc_params
from eos.analytics.estimators._cdcc_recursion import (
    cdcc_step,
    correlation_from_q,
    pd_floor,
)
from eos.analytics.estimators._garch_marginals import GARCHParams, fit_garch_marginal
from eos.analytics.estimators.base import as_frame
from eos.domain.panels import ReturnPanel

# minimum observations needed for stable cDCC fit, rough rule of thumb:
# need GARCH parameters per series (~4) plus DCC parameters (2) plus headroom
MIN_OBSERVATIONS_PER_INSTRUMENT = 50

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class _FittedDCC:
    # FittedCovariance Protocol surface (end-of-training values):
    covariance: pd.DataFrame
    correlation: pd.DataFrame
    n_obs: int

    # cDCC parameters
    alpha: float
    beta: float
    log_likelihood: float

    # Forecaster state
    q_bar: np.ndarray
    q_last: np.ndarray
    h_last: np.ndarray
    z_last: np.ndarray

    # Marginal model state
    marginal_params: list[GARCHParams]

    symbols: tuple[Hashable, ...]


class DCCGARCH:
    """Two-step DCC-GARCH with cDCC correction (Aielli 2013) and
    GARCH(1,1) Gaussian marginals."""

    def __init__(self, *, max_iter: int = 200, tol: float = 1e-7) -> None:
        self._max_iter = max_iter
        self._tol = tol

    def fit(self, returns: ReturnPanel | pd.DataFrame) -> _FittedDCC:
        returns = as_frame(returns)
        if returns.empty:
            raise ValueError("returns must be non-empty")
        n_obs, n_assets = returns.shape
        min_required = n_assets * MIN_OBSERVATIONS_PER_INSTRUMENT
        if n_obs < min_required:
            raise ValueError(
                f"need at least {min_required} observations for {n_assets} "
                f"instruments; got {n_obs}"
            )
        if not np.isfinite(returns.to_numpy(dtype=float)).all():
            raise ValueError("returns must be finite (no NaN/inf)")

        labels = list(returns.columns)  # the symbols — vendor-neutral identity
        garch_names = tuple(str(c) for c in returns.columns)  # str keys for GARCH plumbing

        # Step 1: per-instrument GARCH(1,1) Gaussian
        marginal_params: list[GARCHParams] = []
        std_residuals = np.zeros((n_obs, n_assets))
        h = np.zeros((n_obs, n_assets))
        for j, sym in enumerate(garch_names):
            mfit = fit_garch_marginal(returns.iloc[:, j], symbol=sym)
            marginal_params.append(mfit.params)
            std_residuals[:, j] = mfit.std_residuals
            h[:, j] = mfit.conditional_variance

        # Step 2: cDCC on standardised residuals with correlation targeting
        q_bar = np.asarray(np.corrcoef(std_residuals, rowvar=False))
        q_bar_floored = pd_floor(q_bar, eps=1e-10)
        if not np.allclose(q_bar, q_bar_floored):
            log.warning("dcc.q_bar.pd_floored")
        alpha, beta, log_likelihood = optimize_cdcc_params(
            std_residuals,
            q_bar=q_bar_floored,
            max_iter=self._max_iter,
            tol=self._tol,
        )

        # Roll Q forward through the training set to capture Q_T
        q = q_bar_floored.copy()
        for t in range(n_obs):
            q = cdcc_step(
                q, std_residuals[t], q_bar=q_bar_floored, alpha=alpha, beta=beta,
            )
        q_last = q

        # End-of-training conditional cov H_T
        h_last = h[-1]
        z_last = std_residuals[-1]
        d_last = np.diag(np.sqrt(h_last))
        r_last = correlation_from_q(q_last)
        cov_last = d_last @ r_last @ d_last

        cov_df = pd.DataFrame(cov_last, index=labels, columns=labels)
        corr_df = pd.DataFrame(r_last, index=labels, columns=labels)

        return _FittedDCC(
            covariance=cov_df,
            correlation=corr_df,
            n_obs=n_obs,
            alpha=alpha,
            beta=beta,
            log_likelihood=log_likelihood,
            q_bar=q_bar_floored,
            q_last=q_last,
            h_last=h_last,
            z_last=z_last,
            marginal_params=marginal_params,
            symbols=tuple(labels),  # identity, so the filter guard matches by symbol
        )
