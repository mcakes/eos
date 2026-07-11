"""Density-aware scoring harness.

Sibling of `evaluate.py`'s `evaluate_path_rolling` — but density forecasts
have no realized-density to compare to, so the harness scores against the
realized return vector directly under the predicted joint density (matched
proper scoring rule).
"""
from __future__ import annotations

from collections.abc import Callable, Iterator

import numpy as np
import pandas as pd

from eos.analytics.density.pairwise import BivariateDensityForecast
from eos.analytics.evaluation.harness import ForecastScore
from eos.analytics.forecasters.base import (
    DensityPathForecaster,
    FittedPairwiseDensity,
)

DensityScorer = Callable[[BivariateDensityForecast, np.ndarray], float]
DensityDiagnosticScorer = Callable[[BivariateDensityForecast], float]


def evaluate_density_path_rolling(
    returns_test: pd.DataFrame,
    *,
    forecaster: DensityPathForecaster,
    fit: FittedPairwiseDensity,
    density_scorers: dict[str, DensityScorer],
    diagnostic_scorers: dict[str, DensityDiagnosticScorer] | None = None,
) -> Iterator[ForecastScore]:
    if returns_test.shape[1] != 2:
        raise ValueError(
            f"returns_test must have exactly 2 columns; got {returns_test.shape[1]}"
        )
    diagnostic_scorers = diagnostic_scorers or {}
    if not (density_scorers or diagnostic_scorers):
        return
    for ts, density in forecaster.forecast_path(fit, returns_test):
        obs = returns_test.loc[ts].to_numpy(dtype=float)
        for name, scorer in density_scorers.items():
            yield ForecastScore(
                timestamp=ts, metric=name, value=scorer(density, obs),
            )
        for name, dscorer in diagnostic_scorers.items():
            yield ForecastScore(
                timestamp=ts, metric=name, value=dscorer(density),
            )
