"""Energy score (strictly proper) for bivariate density forecasts via Monte
Carlo sampling from the forecast."""
from __future__ import annotations

import numpy as np

from eos.analytics.density.pairwise import BivariateDensityForecast


def energy_score_density(
    forecast: BivariateDensityForecast,
    observation: np.ndarray,
    *,
    n_samples: int,
    rng: np.random.Generator,
) -> float:
    """ES(F, y) = E[||X - y||] - 0.5 * E[||X - X'||], lower is better.

    Uses `n_samples` Monte Carlo draws from `forecast`. Pass a seeded
    `np.random.Generator` for reproducibility.
    """
    obs = np.asarray(observation, dtype=float)
    if obs.ndim != 1 or obs.shape[0] != 2:
        raise ValueError(
            f"observation must be 1-D of length 2; got shape {obs.shape}"
        )
    if n_samples <= 0:
        raise ValueError(f"n_samples must be positive; got {n_samples}")
    s1 = forecast.sample(n_samples, rng)
    s2 = forecast.sample(n_samples, rng)
    term_obs = float(np.linalg.norm(s1 - obs, axis=1).mean())
    term_self = float(np.linalg.norm(s1 - s2, axis=1).mean())
    return term_obs - 0.5 * term_self
