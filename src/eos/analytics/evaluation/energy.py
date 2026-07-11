"""Energy score (strictly proper) for multivariate Gaussian forecasts via Monte
Carlo simulation."""
from __future__ import annotations

import numpy as np
import pandas as pd


def energy_score(
    predicted_cov: pd.DataFrame,
    observation: np.ndarray,
    *,
    n_samples: int = 500,
    rng: np.random.Generator | None = None,
) -> float:
    """Estimate the energy score for one observation under N(0, predicted_cov).

    ES(F, y) = E[||X - y||] - 0.5 * E[||X - X'||], X, X' ~ F.

    Lower is better. Uses `n_samples` Monte Carlo draws; for reproducible
    scores pass a seeded `np.random.Generator`.
    """
    obs = np.asarray(observation, dtype=float)
    n = predicted_cov.shape[0]
    if obs.ndim != 1 or obs.shape[0] != n:
        raise ValueError(
            f"observation must have length {n}; got shape {obs.shape}"
        )
    if rng is None:
        rng = np.random.default_rng()
    cov_arr = predicted_cov.to_numpy(dtype=float)
    samples = rng.multivariate_normal(mean=np.zeros(n), cov=cov_arr, size=n_samples)
    samples_alt = rng.multivariate_normal(mean=np.zeros(n), cov=cov_arr, size=n_samples)
    term_obs = float(np.linalg.norm(samples - obs, axis=1).mean())
    term_self = float(np.linalg.norm(samples - samples_alt, axis=1).mean())
    return term_obs - 0.5 * term_self
