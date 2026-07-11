"""Pure-math helpers for HAR(3) regression on a single time series.

`build_har_features` constructs the (n - window_m, 4) feature matrix [const,
RV^d, RV^w, RV^m] paired with one-step-ahead targets. `fit_har_ols` solves
the corresponding OLS system. Both are agnostic to whether the input is a
univariate RV series or one cell of a multivariate cov-matrix series.
"""
from __future__ import annotations

import numpy as np


def build_har_features(
    rv_series: np.ndarray,
    *,
    window_d: int = 1,
    window_w: int = 5,
    window_m: int = 22,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (features, targets) for HAR regression.

    features: shape (n - window_m, 4) with columns [const, RV^d, RV^w, RV^m].
    targets: shape (n - window_m,) — one-step-ahead values rv_series[t+1].

    The first `window_m` observations of `rv_series` are consumed building
    the lookback windows. Each (feature_row, target) pair corresponds to a
    time t where features use information up to t and target is rv at t+1.
    """
    del window_d  # window_d is conceptually 1 lag; the "_d" column is rv_series[t]
    n = rv_series.shape[0]
    if n < window_m + 2:
        raise ValueError(
            f"rv_series too short for window_m={window_m}; need >= {window_m + 2}, "
            f"got {n}"
        )
    n_features = n - window_m
    features = np.empty((n_features, 4))
    targets = np.empty(n_features)
    for k in range(n_features):
        t = window_m - 1 + k                # lookback ends at index t
        features[k, 0] = 1.0
        features[k, 1] = rv_series[t]
        features[k, 2] = rv_series[t - window_w + 1 : t + 1].mean()
        features[k, 3] = rv_series[t - window_m + 1 : t + 1].mean()
        targets[k] = rv_series[t + 1]
    return features, targets


def fit_har_ols(features: np.ndarray, targets: np.ndarray) -> np.ndarray:
    """OLS solve via numpy lstsq. Returns coefficients [β_0, β_d, β_w, β_m]
    of shape (4,). Raises ValueError on a rank-deficient feature matrix."""
    rank = np.linalg.matrix_rank(features)
    if rank < features.shape[1]:
        raise ValueError(
            f"feature matrix is singular (rank {rank} < {features.shape[1]})"
        )
    beta, *_ = np.linalg.lstsq(features, targets, rcond=None)
    return np.asarray(beta, dtype=float)
