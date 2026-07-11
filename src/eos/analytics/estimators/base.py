"""Covariance-estimator protocols and the bridge to the domain value object.

An estimator's `.fit` returns a `_Fitted*` object (private to each module) that
carries whatever the forecasters need — DCC keeps its α/β and last Q, HEAVY its
targeted intercepts. Those are *analytics* state, so they live here beside the
estimators, exactly as `PCAFactorModel` lives beside PCA. Only the clean matrix
is promoted into the domain, via `covariance_matrix_of`.

The protocols are structural (`@runtime_checkable`), so concrete fits satisfy
them without inheriting. `fit` takes a bare `pd.DataFrame` because the path
forecasters re-fit on raw rolling windows internally; the columns are
`InstrumentId`s (pandas treats them as opaque labels), so vendor-neutral identity
survives end to end. Top-level callers may hand a `ReturnPanel` instead — every
estimator unwraps it with `as_frame`.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

import pandas as pd

from eos.domain.matrices import CovarianceMatrix
from eos.domain.panels import ReturnPanel


@runtime_checkable
class FittedCovariance(Protocol):
    @property
    def covariance(self) -> pd.DataFrame: ...
    @property
    def correlation(self) -> pd.DataFrame: ...
    @property
    def n_obs(self) -> int: ...


@runtime_checkable
class CovarianceEstimator(Protocol):
    def fit(self, returns: pd.DataFrame) -> FittedCovariance: ...


def as_frame(returns: ReturnPanel | pd.DataFrame) -> pd.DataFrame:
    """Accept either the domain panel or a raw frame; hand back the frame."""
    if isinstance(returns, ReturnPanel):
        return returns.frame
    return returns


def covariance_matrix_of(fit: FittedCovariance) -> CovarianceMatrix:
    """Promote a fit's covariance into the validated domain value object."""
    return CovarianceMatrix(frame=fit.covariance, n_obs=fit.n_obs)
