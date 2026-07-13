"""BottomUpRCForecaster: estimate a constituent covariance, aggregate to
index covariance via known weights."""
from __future__ import annotations

from collections.abc import Hashable
from dataclasses import dataclass

import numpy as np
import pandas as pd

from eos.analytics.estimators.base import CovarianceEstimator
from eos.analytics.estimators.sample import correlation_from_cov
from eos.analytics.forecasters._index_aggregation import aggregate_to_index_cov
from eos.domain.reference import IndexComposition

_UNIT_SUM_TOL = 1e-6


@dataclass(frozen=True)
class _FittedBottomUpRC:
    covariance: pd.DataFrame                          # (K, K) index cov
    correlation: pd.DataFrame                         # (K, K) index corr
    n_obs: int                                        # constituent rows used
    constituent_cov: pd.DataFrame                     # (N, N) post-clipping
    composition: IndexComposition                     # weights snapshot used
    constituent_symbols: tuple[Hashable, ...]
    index_symbols: tuple[Hashable, ...]
    training_constituent_returns: pd.DataFrame        # (T, N)


class BottomUpRCForecaster:
    """Fit a constituent cov; aggregate to index cov via known weights."""

    def __init__(self, *, cov_estimator: CovarianceEstimator) -> None:
        self._cov_estimator = cov_estimator

    def fit(
        self,
        constituent_returns: pd.DataFrame,
        composition: IndexComposition,
    ) -> _FittedBottomUpRC:
        if constituent_returns.empty:
            raise ValueError("constituent_returns must be non-empty")
        if list(composition.weights.index) != list(constituent_returns.columns):
            raise ValueError(
                "composition.weights.index does not match "
                "constituent_returns.columns"
            )
        col_sums = composition.weights.sum(axis=0).to_numpy(dtype=float)
        if np.any(np.abs(col_sums - 1.0) > _UNIT_SUM_TOL):
            raise ValueError(
                f"composition weights columns must sum to 1.0; got {col_sums}"
            )

        constituent_fit = self._cov_estimator.fit(constituent_returns)
        sigma_n = constituent_fit.covariance
        weights_arr = composition.weights.to_numpy(dtype=float)
        sigma_k_arr = aggregate_to_index_cov(sigma_n.to_numpy(), weights_arr)
        idx_cols = list(composition.weights.columns)
        sigma_k = pd.DataFrame(sigma_k_arr, index=idx_cols, columns=idx_cols)
        corr_k = pd.DataFrame(
            correlation_from_cov(sigma_k_arr),
            index=idx_cols, columns=idx_cols,
        )
        return _FittedBottomUpRC(
            covariance=sigma_k,
            correlation=corr_k,
            n_obs=constituent_returns.shape[0],
            constituent_cov=sigma_n,
            composition=composition,
            constituent_symbols=tuple(constituent_returns.columns),
            index_symbols=tuple(idx_cols),
            training_constituent_returns=constituent_returns.copy(),
        )

    def forecast(
        self, fit: _FittedBottomUpRC, h: int = 1,
    ) -> list[pd.DataFrame]:
        """Static forecast: returns h copies of fit.covariance. Rolling
        refresh lives in BottomUpRCPathForecaster."""
        if h < 1:
            raise ValueError(f"h must be >= 1; got {h}")
        return [fit.covariance.copy() for _ in range(h)]
