from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd
import pytest

from eos.analytics.estimators.base import FittedCovariance
from eos.analytics.estimators.eigenvalue_clipped import (
    EigenvalueClippedCovariance,
)
from eos.analytics.forecasters.bottom_up_rc import (
    BottomUpRCForecaster,
    _FittedBottomUpRC,
)
from eos.domain.instruments import InstrumentId, equity, index
from eos.domain.reference import IndexComposition

_IDX_A = index("IDX_A")
_IDX_B = index("IDX_B")


def _make_returns(rng: np.random.Generator, t: int, n: int) -> pd.DataFrame:
    return pd.DataFrame(
        rng.standard_normal((t, n)),
        columns=[equity(f"C{i}") for i in range(n)],
        index=pd.date_range("2024-01-02", periods=t, freq="min", tz="UTC"),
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


def test_fit_returns_fitted_bottom_up_rc() -> None:
    rng = np.random.default_rng(0)
    returns = _make_returns(rng, t=300, n=6)
    composition = _make_composition(list(returns.columns))
    forecaster = BottomUpRCForecaster(
        cov_estimator=EigenvalueClippedCovariance(),
    )
    fit = forecaster.fit(returns, composition)
    assert isinstance(fit, _FittedBottomUpRC)


def test_fit_satisfies_fitted_covariance_protocol() -> None:
    rng = np.random.default_rng(1)
    returns = _make_returns(rng, t=300, n=6)
    composition = _make_composition(list(returns.columns))
    forecaster = BottomUpRCForecaster(
        cov_estimator=EigenvalueClippedCovariance(),
    )
    fit = forecaster.fit(returns, composition)
    assert isinstance(fit, FittedCovariance)


def test_index_cov_shape_is_k_by_k() -> None:
    rng = np.random.default_rng(2)
    returns = _make_returns(rng, t=300, n=6)
    composition = _make_composition(list(returns.columns))
    forecaster = BottomUpRCForecaster(
        cov_estimator=EigenvalueClippedCovariance(),
    )
    fit = forecaster.fit(returns, composition)
    assert fit.covariance.shape == (2, 2)
    assert list(fit.covariance.columns) == [_IDX_A, _IDX_B]
    assert list(fit.covariance.index) == [_IDX_A, _IDX_B]


def test_constituent_cov_shape_is_n_by_n() -> None:
    rng = np.random.default_rng(3)
    returns = _make_returns(rng, t=300, n=6)
    composition = _make_composition(list(returns.columns))
    forecaster = BottomUpRCForecaster(
        cov_estimator=EigenvalueClippedCovariance(),
    )
    fit = forecaster.fit(returns, composition)
    assert fit.constituent_cov.shape == (6, 6)
    assert list(fit.constituent_cov.columns) == [equity(f"C{i}") for i in range(6)]


def test_correlation_is_unit_diagonal() -> None:
    rng = np.random.default_rng(4)
    returns = _make_returns(rng, t=300, n=6)
    composition = _make_composition(list(returns.columns))
    forecaster = BottomUpRCForecaster(
        cov_estimator=EigenvalueClippedCovariance(),
    )
    fit = forecaster.fit(returns, composition)
    np.testing.assert_allclose(np.diag(fit.correlation.to_numpy()), 1.0)


def test_n_obs_equals_returns_length() -> None:
    rng = np.random.default_rng(5)
    returns = _make_returns(rng, t=250, n=6)
    composition = _make_composition(list(returns.columns))
    forecaster = BottomUpRCForecaster(
        cov_estimator=EigenvalueClippedCovariance(),
    )
    fit = forecaster.fit(returns, composition)
    assert fit.n_obs == 250


def test_training_returns_preserved_on_fit() -> None:
    rng = np.random.default_rng(6)
    returns = _make_returns(rng, t=300, n=6)
    composition = _make_composition(list(returns.columns))
    forecaster = BottomUpRCForecaster(
        cov_estimator=EigenvalueClippedCovariance(),
    )
    fit = forecaster.fit(returns, composition)
    pd.testing.assert_frame_equal(fit.training_constituent_returns, returns)


def test_forecast_returns_h_copies_of_fit_covariance() -> None:
    rng = np.random.default_rng(7)
    returns = _make_returns(rng, t=300, n=6)
    composition = _make_composition(list(returns.columns))
    forecaster = BottomUpRCForecaster(
        cov_estimator=EigenvalueClippedCovariance(),
    )
    fit = forecaster.fit(returns, composition)
    out = forecaster.forecast(fit, h=3)
    assert len(out) == 3
    for f in out:
        pd.testing.assert_frame_equal(f, fit.covariance)


def test_rejects_mismatched_composition_index() -> None:
    rng = np.random.default_rng(8)
    returns = _make_returns(rng, t=300, n=6)
    bad_composition = _make_composition([equity(f"X{i}") for i in range(1, 7)])
    forecaster = BottomUpRCForecaster(
        cov_estimator=EigenvalueClippedCovariance(),
    )
    with pytest.raises(ValueError, match="composition"):
        forecaster.fit(returns, bad_composition)


def test_rejects_non_unit_weight_columns() -> None:
    rng = np.random.default_rng(9)
    returns = _make_returns(rng, t=300, n=6)
    composition = _make_composition(list(returns.columns))
    # Break the unit-sum constraint. eos promotes this invariant into the domain
    # type, so constructing the IndexComposition is itself the rejection.
    bad_weights = composition.weights.copy()
    bad_weights.iloc[0, 0] = 2.5
    with pytest.raises(ValueError, match="sum"):
        IndexComposition(weights=bad_weights, as_of=composition.as_of)
