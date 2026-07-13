"""Forecaster protocols. Two cadences, deliberately kept separate.

A `CovarianceForecaster` answers "given this fit, what is the cov h steps out?"
in one shot. A `PathForecaster` is stateful: it walks a stream of observations
and yields the one-step-ahead cov conditional on everything seen so far — the
shape an out-of-sample evaluation loop consumes. `fit` lives on the concrete
classes, not the protocol, because each family's fit object differs.

The density/pair-copula forecasters yield a `BivariateDensityForecast` per step
instead of a covariance matrix — their protocols live here too.
"""

from __future__ import annotations

from collections.abc import Hashable, Iterator, Sequence
from typing import Protocol, runtime_checkable

import pandas as pd

from eos.analytics.density.pairwise import BivariateDensityForecast
from eos.analytics.estimators.base import FittedCovariance
from eos.domain.matrices import CovarianceMatrix


@runtime_checkable
class CovarianceForecaster(Protocol):
    def forecast(self, fit: FittedCovariance, h: int = 1) -> list[pd.DataFrame]:
        """Return h covariance matrices: element i is the cov i+1 steps ahead."""
        ...


@runtime_checkable
class PathForecaster(Protocol):
    def forecast_path(
        self, fit: FittedCovariance, observations: pd.DataFrame
    ) -> Iterator[tuple[pd.Timestamp, pd.DataFrame]]:
        """For each row of `observations` (post-training), yield
        (timestamp, one-step-ahead cov conditional on prior rows)."""
        ...


@runtime_checkable
class FittedPairwiseDensity(Protocol):
    @property
    def symbol_a(self) -> Hashable: ...
    @property
    def symbol_b(self) -> Hashable: ...
    @property
    def n_obs(self) -> int: ...


def covariance_forecast_of(
    forecasts: Sequence[pd.DataFrame], n_obs: int
) -> list[CovarianceMatrix]:
    """Promote a covariance forecast — h bare frames — into validated domain matrices.

    The multi-step analogue of `covariance_matrix_of`: this is where the numeric
    dialect the forecasters speak re-enters the domain. The frames must carry
    `str` symbol labels — `CovarianceMatrix` rejects positional/anonymous columns,
    so promotion is where a labelled matrix is reasserted. `n_obs` is the fit's
    sample size; a forecast inherits the conditioning set it was projected from.
    """
    return [CovarianceMatrix(frame=f, n_obs=n_obs) for f in forecasts]


@runtime_checkable
class DensityPathForecaster(Protocol):
    def forecast_path(
        self, fit: FittedPairwiseDensity, observations: pd.DataFrame
    ) -> Iterator[tuple[pd.Timestamp, BivariateDensityForecast]]:
        """For each row of `observations`, yield (timestamp, one-step-ahead
        bivariate density conditional on prior rows)."""
        ...
