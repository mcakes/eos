"""Sample covariance with Marchenko-Pastur bulk-eigenvalue clipping."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from eos.analytics.estimators.base import as_frame
from eos.analytics.estimators.sample import correlation_from_cov
from eos.analytics.factor_models.selection import marchenko_pastur_edge
from eos.domain.panels import ReturnPanel


@dataclass(frozen=True)
class _FittedClipped:
    covariance: pd.DataFrame
    correlation: pd.DataFrame
    n_obs: int


class EigenvalueClippedCovariance:
    """Sample covariance with Marchenko-Pastur bulk clipping.

    Eigenvalues inside the MP support are replaced by their average (preserves
    bulk trace). Eigenvalues above the upper MP edge are kept as signal.
    If `n_signal_keep` is set, the top-k eigenvalues are additionally
    force-kept regardless of the MP edge."""

    def __init__(self, *, n_signal_keep: int | None = None) -> None:
        if n_signal_keep is not None and n_signal_keep < 0:
            raise ValueError("n_signal_keep must be non-negative or None")
        self._n_signal_keep = n_signal_keep

    def fit(self, returns: ReturnPanel | pd.DataFrame) -> _FittedClipped:
        returns = as_frame(returns)
        if returns.empty:
            raise ValueError("returns must be non-empty")
        t, n = returns.shape
        if t < n + 2:
            raise ValueError(
                f"need T >= N + 2 for MP clipping; got T={t}, N={n}"
            )
        if self._n_signal_keep is not None and self._n_signal_keep >= n:
            raise ValueError(
                f"n_signal_keep={self._n_signal_keep} must be < N={n}; "
                "use None to let the MP threshold decide."
            )
        x = returns.to_numpy(dtype=float)
        if not np.isfinite(x).all():
            raise ValueError("returns contains non-finite values")
        x = x - x.mean(axis=0, keepdims=True)
        sample_cov = (x.T @ x) / (t - 1)
        eigvals, eigvecs = np.linalg.eigh(sample_cov)  # ascending

        # Iterate twice to refine σ² from the bulk
        sigma_sq = float(eigvals.mean())
        q = n / t
        for _ in range(2):
            lambda_plus = marchenko_pastur_edge(q, sigma_sq)
            bulk_mask = eigvals <= lambda_plus
            if not bulk_mask.any():
                break
            sigma_sq = float(eigvals[bulk_mask].mean())

        lambda_plus = sigma_sq * (1.0 + np.sqrt(q)) ** 2
        signal_mask = eigvals > lambda_plus
        if self._n_signal_keep is not None and self._n_signal_keep > 0:
            keep_top_k = np.zeros(n, dtype=bool)
            keep_top_k[-self._n_signal_keep:] = True
            signal_mask = signal_mask | keep_top_k

        if signal_mask.all():
            # No bulk left to average over — fall back to overall mean
            bulk_avg = float(eigvals.mean())
        else:
            bulk_avg = float(eigvals[~signal_mask].mean())

        clipped = np.where(signal_mask, eigvals, bulk_avg)
        cov_arr = eigvecs @ np.diag(clipped) @ eigvecs.T
        cov_arr = 0.5 * (cov_arr + cov_arr.T)

        cols = list(returns.columns)
        cov_df = pd.DataFrame(cov_arr, index=cols, columns=cols)
        corr_df = pd.DataFrame(
            correlation_from_cov(cov_arr), index=cols, columns=cols,
        )
        return _FittedClipped(covariance=cov_df, correlation=corr_df, n_obs=t)
