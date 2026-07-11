from dataclasses import dataclass

import numpy as np
import pandas as pd
import pytest

from eos.analytics.estimators.sample import SampleCovariance
from eos.analytics.forecasters._daily_cov_series import daily_realized_cov_series
from eos.analytics.forecasters.base import PathForecaster
from eos.analytics.forecasters.heavy import HEAVYForecaster
from eos.analytics.forecasters.heavy_path import HEAVYPathForecaster


def _intraday(n_per_day: int, n_days: int, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = n_per_day * n_days
    starts = pd.date_range("2024-01-02", periods=n_days, freq="1D", tz="UTC")
    timestamps = []
    for start in starts:
        timestamps.extend(
            start + pd.Timedelta(minutes=i) for i in range(n_per_day)
        )
    idx = pd.DatetimeIndex(timestamps)
    return pd.DataFrame(
        rng.normal(0, 0.001, size=(rows, 2)),
        index=idx,
        columns=["A", "B"],
    )


def _fit_on_intraday(rets: pd.DataFrame) -> object:
    rc_pairs = list(daily_realized_cov_series(
        rets, estimator=SampleCovariance(), period="1D",
    ))
    daily_returns = rets.resample("1D").sum().loc[
        [ts for ts, _ in rc_pairs]
    ]
    return HEAVYForecaster(min_observations=5).fit(daily_returns, rc_pairs)


def test_satisfies_path_forecaster_protocol() -> None:
    pf: PathForecaster = HEAVYPathForecaster(
        cov_estimator=SampleCovariance(),
        period="1D",
    )
    assert isinstance(pf, PathForecaster)


def test_yields_one_pair_per_observation_row() -> None:
    train = _intraday(n_per_day=60, n_days=12, seed=0)
    test = _intraday(n_per_day=60, n_days=4, seed=1)
    test.index = test.index + pd.Timedelta(days=12)
    fit = _fit_on_intraday(train)
    pf = HEAVYPathForecaster(
        cov_estimator=SampleCovariance(),
        period="1D",
    )
    out = list(pf.forecast_path(fit, test))
    assert len(out) == len(test)
    for ts, cov in out:
        assert isinstance(ts, pd.Timestamp)
        assert isinstance(cov, pd.DataFrame)
        assert cov.shape == (2, 2)


def test_forecast_constant_within_day() -> None:
    train = _intraday(n_per_day=60, n_days=12, seed=0)
    test = _intraday(n_per_day=60, n_days=3, seed=1)
    test.index = test.index + pd.Timedelta(days=12)
    fit = _fit_on_intraday(train)
    pf = HEAVYPathForecaster(
        cov_estimator=SampleCovariance(),
        period="1D",
    )
    out = list(pf.forecast_path(fit, test))
    by_day: dict[pd.Timestamp, list[pd.DataFrame]] = {}
    for ts, cov in out:
        day = ts.normalize()
        by_day.setdefault(day, []).append(cov)
    for covs in by_day.values():
        for c in covs[1:]:
            pd.testing.assert_frame_equal(c, covs[0])


def test_forecast_changes_at_day_boundary() -> None:
    train = _intraday(n_per_day=60, n_days=12, seed=0)
    test = _intraday(n_per_day=60, n_days=3, seed=3)
    test.index = test.index + pd.Timedelta(days=12)
    fit = _fit_on_intraday(train)
    pf = HEAVYPathForecaster(
        cov_estimator=SampleCovariance(),
        period="1D",
    )
    out = list(pf.forecast_path(fit, test))
    days = [ts.normalize() for ts, _ in out]
    boundary_indices = [
        i for i in range(1, len(days)) if days[i] != days[i - 1]
    ]
    assert boundary_indices, "test window must span at least one day boundary"
    bi = boundary_indices[0]
    # The path forecaster caches `current_forecast` within a period and only
    # rebuilds it after a boundary update. A fresh object across the boundary
    # is the cleanest evidence that an update fired (without depending on the
    # numerical magnitude of the change, which on iid Gaussian data would be
    # genuinely tiny because the optimizer correctly identifies near-zero
    # persistence).
    assert out[bi][1] is not out[bi - 1][1]
    assert out[bi - 1][1] is out[bi - 2][1]


def test_all_forecasts_pd() -> None:
    train = _intraday(n_per_day=60, n_days=12, seed=0)
    test = _intraday(n_per_day=60, n_days=2, seed=2)
    test.index = test.index + pd.Timedelta(days=12)
    fit = _fit_on_intraday(train)
    pf = HEAVYPathForecaster(
        cov_estimator=SampleCovariance(),
        period="1D",
    )
    for _ts, cov in pf.forecast_path(fit, test):
        eigs = np.linalg.eigvalsh(cov.to_numpy())
        assert (eigs > -1e-10).all()


def test_rejects_non_heavy_fit() -> None:
    @dataclass(frozen=True)
    class _OtherFit:
        covariance: pd.DataFrame
        correlation: pd.DataFrame
        n_obs: int

    cov = pd.DataFrame(np.eye(2), index=["A", "B"], columns=["A", "B"])
    other = _OtherFit(covariance=cov, correlation=cov, n_obs=10)
    obs = _intraday(n_per_day=10, n_days=1)
    pf = HEAVYPathForecaster(
        cov_estimator=SampleCovariance(),
        period="1D",
    )
    with pytest.raises(TypeError, match="_FittedHEAVY"):
        list(pf.forecast_path(other, obs))  # type: ignore[arg-type]
