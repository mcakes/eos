"""Evaluation harness: roll predictions against realised cov / observations and
score with a configurable set of metrics."""
from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import dataclass

import numpy as np
import pandas as pd

from eos.analytics.estimators.base import FittedCovariance
from eos.analytics.estimators.realized import rolling_realized_covariance
from eos.analytics.forecasters.base import CovarianceForecaster, PathForecaster

MatrixScorer = Callable[[pd.DataFrame, pd.DataFrame], float]
VectorScorer = Callable[[pd.DataFrame, np.ndarray], float]
DiagnosticScorer = Callable[[pd.DataFrame], float]


@dataclass(frozen=True)
class ForecastScore:
    timestamp: pd.Timestamp
    metric: str
    value: float


def evaluate_rolling(
    returns_test: pd.DataFrame,
    *,
    forecaster: CovarianceForecaster,
    fit: FittedCovariance,
    realized_window: int,
    matrix_scorers: dict[str, MatrixScorer],
    vector_scorers: dict[str, VectorScorer],
    diagnostic_scorers: dict[str, DiagnosticScorer] | None = None,
) -> Iterator[ForecastScore]:
    """For each timestamp `t` in the test set where realized cov is computable,
    produce a one-step-ahead forecast and score it against the rolling realised
    cov ending at `t` (matrix scorers) and against the observed return at `t`
    (vector scorers). Diagnostics are computed on the predicted cov."""
    diagnostic_scorers = diagnostic_scorers or {}
    if not (matrix_scorers or vector_scorers or diagnostic_scorers):
        return
    realized_iter = rolling_realized_covariance(returns_test, window=realized_window)
    for ts, realized in realized_iter:
        forecasts = forecaster.forecast(fit, h=1)
        predicted = forecasts[0]
        for mname, mscorer in matrix_scorers.items():
            yield ForecastScore(
                timestamp=ts, metric=mname, value=mscorer(predicted, realized),
            )
        if vector_scorers:
            obs = returns_test.loc[ts].to_numpy(dtype=float)
            for vname, vscorer in vector_scorers.items():
                yield ForecastScore(
                    timestamp=ts, metric=vname, value=vscorer(predicted, obs),
                )
        for dname, dscorer in diagnostic_scorers.items():
            yield ForecastScore(
                timestamp=ts, metric=dname, value=dscorer(predicted),
            )


def evaluate_path_rolling(
    returns_test: pd.DataFrame,
    *,
    forecaster: PathForecaster,
    fit: FittedCovariance,
    realized_window: int,
    matrix_scorers: dict[str, MatrixScorer],
    vector_scorers: dict[str, VectorScorer],
    diagnostic_scorers: dict[str, DiagnosticScorer] | None = None,
) -> Iterator[ForecastScore]:
    """As `evaluate_rolling` but with a stateful PathForecaster.

    For each timestamp t in `returns_test` where realised cov is computable,
    pair the path-forecaster's prediction at t with the rolling realised cov
    ending at t (matrix scorers) and the observed return at t (vector
    scorers). Diagnostics use the predicted cov."""
    diagnostic_scorers = diagnostic_scorers or {}
    if not (matrix_scorers or vector_scorers or diagnostic_scorers):
        return
    realized_pairs = dict(
        rolling_realized_covariance(returns_test, window=realized_window)
    )
    forecast_pairs = forecaster.forecast_path(fit, returns_test)
    for ts, predicted in forecast_pairs:
        if ts not in realized_pairs:
            continue
        realized = realized_pairs[ts]
        for mname, mscorer in matrix_scorers.items():
            yield ForecastScore(
                timestamp=ts, metric=mname, value=mscorer(predicted, realized),
            )
        if vector_scorers:
            obs = returns_test.loc[ts].to_numpy(dtype=float)
            for vname, vscorer in vector_scorers.items():
                yield ForecastScore(
                    timestamp=ts, metric=vname, value=vscorer(predicted, obs),
                )
        for dname, dscorer in diagnostic_scorers.items():
            yield ForecastScore(
                timestamp=ts, metric=dname, value=dscorer(predicted),
            )


def evaluate_path_rolling_split(
    *,
    returns_for_scoring: pd.DataFrame,
    observations_for_forecaster: pd.DataFrame,
    forecaster: PathForecaster,
    fit: FittedCovariance,
    realized_window: int,
    matrix_scorers: dict[str, MatrixScorer],
    vector_scorers: dict[str, VectorScorer],
    diagnostic_scorers: dict[str, DiagnosticScorer] | None = None,
) -> Iterator[ForecastScore]:
    """Like `evaluate_path_rolling` but decouples the scoring frame from the
    forecaster's observation stream.

    Realized cov (for matrix scorers) is computed from `returns_for_scoring`;
    the forecaster iterates over `observations_for_forecaster`. Vector scorers
    are applied to the observed row from `returns_for_scoring` (the
    scoring-domain return) so that the gaussian-log-likelihood-style scores
    are evaluated under the predicted index cov.

    Pre-condition: timestamp index of both frames matches exactly.
    """
    if returns_for_scoring.empty or observations_for_forecaster.empty:
        raise ValueError(
            "returns_for_scoring and observations_for_forecaster must be "
            "non-empty"
        )
    if not returns_for_scoring.index.equals(observations_for_forecaster.index):
        raise ValueError(
            "returns_for_scoring.index must match "
            "observations_for_forecaster.index"
        )
    diagnostic_scorers = diagnostic_scorers or {}
    if not (matrix_scorers or vector_scorers or diagnostic_scorers):
        return
    realized_pairs = dict(
        rolling_realized_covariance(returns_for_scoring, window=realized_window)
    )
    forecast_pairs = forecaster.forecast_path(fit, observations_for_forecaster)
    for ts, predicted in forecast_pairs:
        if ts not in realized_pairs:
            continue
        realized = realized_pairs[ts]
        for mname, mscorer in matrix_scorers.items():
            yield ForecastScore(
                timestamp=ts, metric=mname, value=mscorer(predicted, realized),
            )
        if vector_scorers:
            obs = returns_for_scoring.loc[ts].to_numpy(dtype=float)
            for vname, vscorer in vector_scorers.items():
                yield ForecastScore(
                    timestamp=ts, metric=vname, value=vscorer(predicted, obs),
                )
        for dname, dscorer in diagnostic_scorers.items():
            yield ForecastScore(
                timestamp=ts, metric=dname, value=dscorer(predicted),
            )
