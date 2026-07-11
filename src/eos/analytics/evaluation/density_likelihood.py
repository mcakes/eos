"""Log-density scorers for BivariateDensityForecast."""
from __future__ import annotations

from typing import Literal

import numpy as np
from scipy.stats import norm

from eos.analytics.density.pairwise import BivariateDensityForecast


def _validate(observation: np.ndarray) -> np.ndarray:
    obs = np.asarray(observation, dtype=float)
    if obs.ndim != 1 or obs.shape[0] != 2:
        raise ValueError(
            f"observation must be 1-D of length 2; got shape {obs.shape}"
        )
    if not np.isfinite(obs).all():
        raise ValueError("observation must be finite")
    return obs


def joint_log_likelihood(
    forecast: BivariateDensityForecast, observation: np.ndarray,
) -> float:
    obs = _validate(observation)
    return forecast.logpdf(float(obs[0]), float(obs[1]))


def marginal_log_likelihood(
    forecast: BivariateDensityForecast,
    observation: np.ndarray,
    *,
    leg: Literal["a", "b"],
) -> float:
    obs = _validate(observation)
    if leg == "a":
        return float(norm.logpdf(
            obs[0], loc=forecast.mu_a, scale=forecast.sigma_a,
        ))
    if leg == "b":
        return float(norm.logpdf(
            obs[1], loc=forecast.mu_b, scale=forecast.sigma_b,
        ))
    raise ValueError(f"leg must be 'a' or 'b'; got {leg!r}")
