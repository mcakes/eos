from dataclasses import dataclass

import numpy as np
import pandas as pd
import pytest

from eos.analytics.estimators.sample import SampleCovariance
from eos.analytics.forecasters._daily_cov_series import daily_realized_cov_series
from eos.analytics.forecasters.base import PathForecaster
from eos.analytics.forecasters.har_rv import HARRVForecaster
from eos.analytics.forecasters.har_rv_path import HARRVPathForecaster


def _intraday(n_per_day: int, n_days: int, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = n_per_day * n_days
    days = pd.date_range("2024-01-02", periods=n_days, freq="1D", tz="UTC")
    idx = pd.DatetimeIndex(
        [day + pd.Timedelta(minutes=m) for day in days for m in range(n_per_day)]
    )
    return pd.DataFrame(
        rng.normal(0, 0.001, size=(rows, 2)),
        index=idx,
        columns=["A", "B"],
    )


def _fit_on_intraday(rets: pd.DataFrame) -> object:
    series = list(daily_realized_cov_series(
        rets, estimator=SampleCovariance(), period="1D",
    ))
    return HARRVForecaster(window_d=1, window_w=2, window_m=3).fit(series)


def test_satisfies_path_forecaster_protocol() -> None:
    pf: PathForecaster = HARRVPathForecaster(
        cov_estimator=SampleCovariance(),
        period="1D",
        window_d=1,
        window_w=2,
        window_m=3,
    )
    assert isinstance(pf, PathForecaster)


def test_yields_one_pair_per_observation_row() -> None:
    train = _intraday(n_per_day=60, n_days=8, seed=0)
    test = _intraday(n_per_day=60, n_days=4, seed=1)
    test.index = test.index + pd.Timedelta(days=8)
    fit = _fit_on_intraday(train)
    pf = HARRVPathForecaster(
        cov_estimator=SampleCovariance(),
        period="1D",
        window_d=1, window_w=2, window_m=3,
    )
    out = list(pf.forecast_path(fit, test))
    assert len(out) == len(test)
    for ts, cov in out:
        assert isinstance(ts, pd.Timestamp)
        assert isinstance(cov, pd.DataFrame)
        assert cov.shape == (2, 2)


def test_forecast_constant_within_day() -> None:
    train = _intraday(n_per_day=60, n_days=8, seed=0)
    test = _intraday(n_per_day=60, n_days=3, seed=1)
    test.index = test.index + pd.Timedelta(days=8)
    fit = _fit_on_intraday(train)
    pf = HARRVPathForecaster(
        cov_estimator=SampleCovariance(),
        period="1D",
        window_d=1, window_w=2, window_m=3,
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
    """At a day rollover the path forecaster has just updated the HAR fit
    with the just-closed day's realized cov, so the forecast emitted at the
    first row of the new day differs from the forecast at the last row of
    the previous day (with random returns this difference is essentially
    always nonzero)."""
    train = _intraday(n_per_day=60, n_days=8, seed=0)
    test = _intraday(n_per_day=60, n_days=3, seed=3)
    test.index = test.index + pd.Timedelta(days=8)
    fit = _fit_on_intraday(train)
    pf = HARRVPathForecaster(
        cov_estimator=SampleCovariance(),
        period="1D",
        window_d=1, window_w=2, window_m=3,
    )
    out = list(pf.forecast_path(fit, test))
    days = [ts.normalize() for ts, _ in out]
    boundary_indices = [
        i for i in range(1, len(days)) if days[i] != days[i - 1]
    ]
    assert boundary_indices, "test window must span at least one day boundary"
    bi = boundary_indices[0]
    last_of_prev = out[bi - 1][1].to_numpy()
    first_of_next = out[bi][1].to_numpy()
    assert not np.allclose(last_of_prev, first_of_next)


def test_all_forecasts_pd() -> None:
    train = _intraday(n_per_day=60, n_days=8, seed=0)
    test = _intraday(n_per_day=60, n_days=2, seed=2)
    test.index = test.index + pd.Timedelta(days=8)
    fit = _fit_on_intraday(train)
    pf = HARRVPathForecaster(
        cov_estimator=SampleCovariance(),
        period="1D",
        window_d=1, window_w=2, window_m=3,
    )
    for _ts, cov in pf.forecast_path(fit, test):
        eigs = np.linalg.eigvalsh(cov.to_numpy())
        assert (eigs > -1e-10).all()


def test_rejects_non_har_fit() -> None:
    @dataclass(frozen=True)
    class _OtherFit:
        covariance: pd.DataFrame
        correlation: pd.DataFrame
        n_obs: int

    cov = pd.DataFrame(np.eye(2), index=["A", "B"], columns=["A", "B"])
    other = _OtherFit(covariance=cov, correlation=cov, n_obs=10)
    obs = _intraday(n_per_day=10, n_days=1)
    pf = HARRVPathForecaster(
        cov_estimator=SampleCovariance(),
        period="1D",
        window_d=1, window_w=2, window_m=3,
    )
    with pytest.raises(TypeError, match="_FittedHARRV"):
        list(pf.forecast_path(other, obs))  # type: ignore[arg-type]
