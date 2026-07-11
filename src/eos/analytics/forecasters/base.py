"""Forecaster protocols. Two cadences, deliberately kept separate.

A `CovarianceForecaster` answers "given this fit, what is the cov h steps out?"
in one shot. A `PathForecaster` is stateful: it walks a stream of observations
and yields the one-step-ahead cov conditional on everything seen so far — the
shape an out-of-sample evaluation loop consumes. `fit` lives on the concrete
classes, not the protocol, because each family's fit object differs.

The density/pair-copula forecasters from covmgr are intentionally not ported
here yet; they depend on the copula/density stack, which is a later wave.
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import Protocol, runtime_checkable

import pandas as pd

from eos.analytics.estimators.base import FittedCovariance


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
