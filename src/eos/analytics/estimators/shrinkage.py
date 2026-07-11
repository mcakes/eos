"""Linear shrinkage to scaled identity (Ledoit-Wolf 2004), via sklearn."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.covariance import LedoitWolf

from eos.analytics.estimators.base import as_frame
from eos.analytics.estimators.sample import correlation_from_cov
from eos.domain.panels import ReturnPanel


@dataclass(frozen=True)
class _FittedShrinkage:
    covariance: pd.DataFrame
    correlation: pd.DataFrame
    n_obs: int
    shrinkage_: float


class LedoitWolfCovariance:
    """Wraps `sklearn.covariance.LedoitWolf`. Returns a fit exposing covariance,
    correlation, n_obs, and the estimated shrinkage coefficient."""

    def __init__(self, *, assume_centered: bool = False) -> None:
        self._assume_centered = assume_centered

    def fit(self, returns: ReturnPanel | pd.DataFrame) -> _FittedShrinkage:
        returns = as_frame(returns)
        if returns.empty:
            raise ValueError("returns must be non-empty")
        x = returns.to_numpy(dtype=float)
        lw = LedoitWolf(assume_centered=self._assume_centered).fit(x)
        cov_arr = np.asarray(lw.covariance_)
        cols = list(returns.columns)
        cov_df = pd.DataFrame(cov_arr, index=cols, columns=cols)
        corr_df = pd.DataFrame(
            correlation_from_cov(cov_arr), index=cols, columns=cols,
        )
        return _FittedShrinkage(
            covariance=cov_df,
            correlation=corr_df,
            n_obs=returns.shape[0],
            shrinkage_=float(lw.shrinkage_),
        )
