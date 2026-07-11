from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd
import pytest

from eos.analytics.estimators.eigenvalue_clipped import (
    EigenvalueClippedCovariance,
)
from eos.analytics.forecasters.base import PathForecaster
from eos.analytics.forecasters.bottom_up_rc import BottomUpRCForecaster
from eos.analytics.forecasters.bottom_up_rc_path import (
    BottomUpRCPathForecaster,
)
from eos.domain.instruments import InstrumentId, equity, index
from eos.domain.reference import IndexComposition

_IDX_A = index("IDX_A")
_IDX_B = index("IDX_B")


def _make_returns(
    rng: np.random.Generator, t: int, n: int, start: str,
) -> pd.DataFrame:
    return pd.DataFrame(
        rng.standard_normal((t, n)),
        columns=[equity(f"C{i}") for i in range(n)],
        index=pd.date_range(start, periods=t, freq="min", tz="UTC"),
    )


def _make_composition(constituents: list[InstrumentId]) -> IndexComposition:
    n = len(constituents)
    half = n // 2
    weights = pd.DataFrame(
        0.0, index=constituents, columns=[_IDX_A, _IDX_B],
    )
    weights.iloc[:half, 0] = 1.0 / half
    weights.iloc[half:, 1] = 1.0 / (n - half)
    return IndexComposition(weights=weights, as_of=date(2024, 1, 15))


def _fit_on(returns: pd.DataFrame) -> object:
    composition = _make_composition(list(returns.columns))
    return BottomUpRCForecaster(
        cov_estimator=EigenvalueClippedCovariance(),
    ).fit(returns, composition)


def test_satisfies_path_forecaster_protocol() -> None:
    forecaster = BottomUpRCPathForecaster(
        cov_estimator=EigenvalueClippedCovariance(),
        composition=_make_composition([equity(f"C{i}") for i in range(6)]),
        period="1D",
        refit_window=200,
    )
    assert isinstance(forecaster, PathForecaster)


def test_yields_one_per_observation_row() -> None:
    rng = np.random.default_rng(0)
    train = _make_returns(rng, t=300, n=6, start="2024-01-02 09:30")
    fit = _fit_on(train)
    test_obs = _make_returns(rng, t=20, n=6, start="2024-01-03 09:30")
    forecaster = BottomUpRCPathForecaster(
        cov_estimator=EigenvalueClippedCovariance(),
        composition=fit.composition,  # type: ignore[attr-defined]
        period="1D",
        refit_window=200,
    )
    out = list(forecaster.forecast_path(fit, test_obs))
    assert len(out) == 20
    for ts, cov in out:
        assert cov.shape == (2, 2)
        assert list(cov.columns) == [_IDX_A, _IDX_B]
        assert ts in test_obs.index


def test_forecast_constant_within_period() -> None:
    """Same period → same forecast emitted at every tick."""
    rng = np.random.default_rng(1)
    train = _make_returns(rng, t=300, n=6, start="2024-01-02 09:30")
    fit = _fit_on(train)
    test_obs = _make_returns(rng, t=10, n=6, start="2024-01-03 09:30")
    forecaster = BottomUpRCPathForecaster(
        cov_estimator=EigenvalueClippedCovariance(),
        composition=fit.composition,  # type: ignore[attr-defined]
        period="1D",
        refit_window=200,
    )
    out = list(forecaster.forecast_path(fit, test_obs))
    # All within 2024-01-03 → all same
    first_cov = out[0][1]
    for _, cov in out:
        pd.testing.assert_frame_equal(cov, first_cov)


def test_forecast_changes_at_period_boundary() -> None:
    """Refresh at boundary → covariance changes when crossing."""
    rng = np.random.default_rng(2)
    train = _make_returns(rng, t=300, n=6, start="2024-01-02 09:30")
    fit = _fit_on(train)
    # 1440 minutes = 1 day; cross at least one boundary
    test_obs = _make_returns(rng, t=2880, n=6, start="2024-01-03 00:00")
    forecaster = BottomUpRCPathForecaster(
        cov_estimator=EigenvalueClippedCovariance(),
        composition=fit.composition,  # type: ignore[attr-defined]
        period="1D",
        refit_window=200,
    )
    out = list(forecaster.forecast_path(fit, test_obs))
    # Day 1 forecast vs day 2 forecast
    by_day: dict[pd.Timestamp, pd.DataFrame] = {}
    for ts, cov in out:
        key = ts.floor("1D")
        by_day.setdefault(key, cov)
    assert len(by_day) >= 2
    days = sorted(by_day.keys())
    assert not np.allclose(
        by_day[days[0]].to_numpy(), by_day[days[1]].to_numpy(),
    )


def test_all_forecasts_are_psd() -> None:
    rng = np.random.default_rng(3)
    train = _make_returns(rng, t=300, n=6, start="2024-01-02 09:30")
    fit = _fit_on(train)
    test_obs = _make_returns(rng, t=2880, n=6, start="2024-01-03 00:00")
    forecaster = BottomUpRCPathForecaster(
        cov_estimator=EigenvalueClippedCovariance(),
        composition=fit.composition,  # type: ignore[attr-defined]
        period="1D",
        refit_window=200,
    )
    for _, cov in forecaster.forecast_path(fit, test_obs):
        eigs = np.linalg.eigvalsh(cov.to_numpy())
        assert (eigs > 0).all()


def test_rejects_wrong_fit_type() -> None:
    rng = np.random.default_rng(4)
    test_obs = _make_returns(rng, t=20, n=6, start="2024-01-03 09:30")
    forecaster = BottomUpRCPathForecaster(
        cov_estimator=EigenvalueClippedCovariance(),
        composition=_make_composition([equity(f"C{i}") for i in range(6)]),
        period="1D",
        refit_window=200,
    )

    class _NotBottomUp:
        covariance = pd.DataFrame()
        correlation = pd.DataFrame()
        n_obs = 0

    with pytest.raises(TypeError, match="BottomUpRC"):
        list(forecaster.forecast_path(_NotBottomUp(), test_obs))  # type: ignore[arg-type]


def test_rejects_column_mismatch() -> None:
    rng = np.random.default_rng(5)
    train = _make_returns(rng, t=300, n=6, start="2024-01-02 09:30")
    fit = _fit_on(train)
    bad_obs = pd.DataFrame(
        rng.standard_normal((10, 6)),
        columns=[equity(f"X{i}") for i in range(6)],
        index=pd.date_range("2024-01-03 09:30", periods=10, freq="min", tz="UTC"),
    )
    forecaster = BottomUpRCPathForecaster(
        cov_estimator=EigenvalueClippedCovariance(),
        composition=fit.composition,  # type: ignore[attr-defined]
        period="1D",
        refit_window=200,
    )
    with pytest.raises(ValueError, match="columns"):
        list(forecaster.forecast_path(fit, bad_obs))


def test_empty_observations_yields_nothing() -> None:
    rng = np.random.default_rng(6)
    train = _make_returns(rng, t=300, n=6, start="2024-01-02 09:30")
    fit = _fit_on(train)
    empty = train.iloc[:0]
    forecaster = BottomUpRCPathForecaster(
        cov_estimator=EigenvalueClippedCovariance(),
        composition=fit.composition,  # type: ignore[attr-defined]
        period="1D",
        refit_window=200,
    )
    assert list(forecaster.forecast_path(fit, empty)) == []
