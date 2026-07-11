"""Plain sample covariance estimator. Also exposes correlation_from_cov for
sibling estimator modules."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from eos.analytics.estimators.base import as_frame
from eos.domain.panels import ReturnPanel


@dataclass(frozen=True)
class _FittedSample:
    covariance: pd.DataFrame
    correlation: pd.DataFrame
    n_obs: int


def correlation_from_cov(cov: np.ndarray) -> np.ndarray:
    """Convert a covariance matrix (numpy 2-D) to a correlation matrix.
    Public so sibling estimator modules (e.g. shrinkage) can reuse it without
    duplicating the math."""
    std = np.sqrt(np.diag(cov))
    outer = np.outer(std, std)
    with np.errstate(invalid="ignore", divide="ignore"):
        corr: np.ndarray = np.divide(cov, outer)
    np.fill_diagonal(corr, 1.0)
    return corr


class SampleCovariance:
    def __init__(self, *, demean: bool = True, ddof: int = 1) -> None:
        self._demean = demean
        self._ddof = ddof

    def fit(self, returns: ReturnPanel | pd.DataFrame) -> _FittedSample:
        returns = as_frame(returns)
        if returns.empty:
            raise ValueError("returns must be non-empty")
        n_obs, _n_cols = returns.shape
        if n_obs <= self._ddof:
            raise ValueError(
                f"need more than ddof={self._ddof} observations; got {n_obs}"
            )
        x = returns.to_numpy(dtype=float)
        if self._demean:
            x = x - x.mean(axis=0, keepdims=True)
        cov_arr = (x.T @ x) / (n_obs - self._ddof)
        corr_arr = correlation_from_cov(cov_arr)
        cols = list(returns.columns)
        cov_df = pd.DataFrame(cov_arr, index=cols, columns=cols)
        corr_df = pd.DataFrame(corr_arr, index=cols, columns=cols)
        return _FittedSample(covariance=cov_df, correlation=corr_df, n_obs=n_obs)
