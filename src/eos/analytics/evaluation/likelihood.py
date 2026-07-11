"""Gaussian log-likelihood under a predicted covariance, with jitter for
marginally non-PD input."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import multivariate_normal

JITTER_TOLERANCE = 1e-9
MAX_JITTER = 1e-6


def _project_to_pd(cov: np.ndarray) -> np.ndarray:
    """If the matrix is marginally non-PD, add a tiny multiple of the identity.
    If the violation is too large, raise."""
    eigs = np.linalg.eigvalsh(cov)
    min_eig = float(eigs.min())
    if min_eig > 0:
        return cov
    if -min_eig > MAX_JITTER:
        raise ValueError(
            f"covariance is not positive-definite (min eig {min_eig:.3e}); "
            f"refusing to jitter beyond {MAX_JITTER:.0e}"
        )
    jitter = max(-min_eig + JITTER_TOLERANCE, JITTER_TOLERANCE)
    return cov + jitter * np.eye(cov.shape[0])


def gaussian_log_likelihood(
    predicted_cov: pd.DataFrame, observation: np.ndarray,
) -> float:
    """Log-density of `observation` under N(0, predicted_cov). Higher is better."""
    obs = np.asarray(observation, dtype=float)
    n = predicted_cov.shape[0]
    if obs.ndim != 1 or obs.shape[0] != n:
        raise ValueError(
            f"observation must have length {n} matching covariance dimension; "
            f"got shape {obs.shape}"
        )
    cov_arr = _project_to_pd(predicted_cov.to_numpy(dtype=float))
    return float(multivariate_normal.logpdf(obs, mean=np.zeros(n), cov=cov_arr))
