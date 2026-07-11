from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np
import pandas as pd

from eos.analytics.estimators.base import FittedCovariance
from eos.analytics.forecasters.base import PathForecaster


@dataclass(frozen=True)
class _DummyFit:
    covariance: pd.DataFrame
    correlation: pd.DataFrame
    n_obs: int


class _DummyPathForecaster:
    def forecast_path(
        self, fit: FittedCovariance, observations: pd.DataFrame,
    ) -> Iterator[tuple[pd.Timestamp, pd.DataFrame]]:
        for ts in observations.index:
            yield ts, fit.covariance


def test_path_forecaster_protocol_is_satisfied_structurally() -> None:
    pf: PathForecaster = _DummyPathForecaster()
    assert isinstance(pf, PathForecaster)


def test_path_forecaster_yields_pairs() -> None:
    cov = pd.DataFrame(np.eye(2), index=["A", "B"], columns=["A", "B"])
    fit = _DummyFit(covariance=cov, correlation=cov, n_obs=10)
    obs = pd.DataFrame(
        np.zeros((3, 2)),
        index=pd.date_range("2024-01-01", periods=3, freq="1min", tz="UTC"),
        columns=["A", "B"],
    )
    out = list(_DummyPathForecaster().forecast_path(fit, obs))
    assert len(out) == 3
    assert out[0][0] == obs.index[0]
    pd.testing.assert_frame_equal(out[0][1], cov)
