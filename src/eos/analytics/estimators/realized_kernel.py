"""Multivariate realized kernel covariance (BNHLS 2011).

Public API: realized_kernel_covariance() function and the
RealizedKernelCovariance Estimator class wrapping it.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from eos.analytics.estimators._bandwidth import optimal_bandwidth
from eos.analytics.estimators._kernels import KERNEL_REGISTRY
from eos.analytics.estimators._refresh_time import refresh_time_align
from eos.analytics.estimators.base import as_frame
from eos.analytics.estimators.sample import correlation_from_cov
from eos.domain.panels import ReturnPanel


def realized_kernel_covariance(
    returns: ReturnPanel | pd.DataFrame,
    *,
    kernel: str = "parzen",
    bandwidth: int | None = None,
    refresh_time: bool = False,
) -> pd.DataFrame:
    """Multivariate realized kernel covariance (BNHLS 2011).

    Σ̂_RK = Γ_0 + Σ_{h=1}^{H} k(h/(H+1)) · (Γ_h + Γ_h')

    where Γ_h is the realized autocovariance at lag h. Result is PSD by
    construction for kernels with non-negative weights (Parzen).

    Parameters
    ----------
    returns : pd.DataFrame
        Wide returns frame (rows = times, columns = symbols).
    kernel : str
        Kernel name from KERNEL_REGISTRY. Currently only "parzen".
    bandwidth : int or None
        Lag count H. If None, computed via optimal_bandwidth(returns).
    refresh_time : bool
        Apply refresh-time alignment before computing the kernel.
        No-op for already-aligned data; required for irregular tick data.
    """
    returns = as_frame(returns)
    if kernel not in KERNEL_REGISTRY:
        raise ValueError(
            f"unknown kernel {kernel!r}; available: {sorted(KERNEL_REGISTRY)}"
        )
    if refresh_time:
        returns = refresh_time_align(returns)
    if returns.shape[0] < 2:
        raise ValueError("need at least 2 observations")
    arr = returns.to_numpy(dtype=float)
    if not np.isfinite(arr).all():
        raise ValueError("returns must be finite (use align_returns upstream)")

    n = arr.shape[0]
    if bandwidth is None:
        H = optimal_bandwidth(returns).H
    else:
        if bandwidth < 0:
            raise ValueError(f"bandwidth must be >= 0, got {bandwidth}")
        if bandwidth >= n:
            raise ValueError(
                f"bandwidth must be < n_obs ({n}); got {bandwidth}"
            )
        H = bandwidth

    weight = KERNEL_REGISTRY[kernel]
    cols = list(returns.columns)

    cov = arr.T @ arr / n                                # Γ_0
    for h in range(1, H + 1):
        gamma_h = arr[h:].T @ arr[:-h] / n              # (p, p)
        cov = cov + weight(h / (H + 1)) * (gamma_h + gamma_h.T)

    return pd.DataFrame(cov, index=cols, columns=cols)


@dataclass(frozen=True)
class _FittedRealizedKernel:
    covariance: pd.DataFrame
    correlation: pd.DataFrame
    n_obs: int
    kernel_name: str
    bandwidth_used: int
    optimal_bandwidth: int | None     # None when caller passed manual H


class RealizedKernelCovariance:
    """Estimator-class wrapper around realized_kernel_covariance.

    Satisfies CovarianceEstimator + FittedCovariance Protocols so the
    estimator composes with evaluate_rolling and StaticForecaster, and
    can be slotted into Hamilton analyses.
    """

    def __init__(
        self,
        *,
        kernel: str = "parzen",
        bandwidth: int | None = None,
        refresh_time: bool = False,
    ) -> None:
        self._kernel = kernel
        self._bandwidth = bandwidth
        self._refresh_time = refresh_time

    def fit(self, returns: ReturnPanel | pd.DataFrame) -> _FittedRealizedKernel:
        returns = as_frame(returns)
        arr = returns.to_numpy(dtype=float)
        if not np.isfinite(arr).all():
            raise ValueError("returns must be finite (use align_returns upstream)")
        if self._bandwidth is None:
            optimal = optimal_bandwidth(returns).H
            bandwidth_used = optimal
            optimal_field: int | None = optimal
        else:
            bandwidth_used = self._bandwidth
            optimal_field = None

        cov_df = realized_kernel_covariance(
            returns,
            kernel=self._kernel,
            bandwidth=bandwidth_used,
            refresh_time=self._refresh_time,
        )
        cov_arr = cov_df.to_numpy(dtype=float)
        corr_arr = correlation_from_cov(cov_arr)
        cols = list(cov_df.columns)
        return _FittedRealizedKernel(
            covariance=cov_df,
            correlation=pd.DataFrame(corr_arr, index=cols, columns=cols),
            n_obs=returns.shape[0],
            kernel_name=self._kernel,
            bandwidth_used=bandwidth_used,
            optimal_bandwidth=optimal_field,
        )
