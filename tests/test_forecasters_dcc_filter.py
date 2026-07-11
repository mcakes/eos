from dataclasses import dataclass

import numpy as np
import pandas as pd
import pytest

from eos.analytics.estimators._cdcc_recursion import cdcc_step, correlation_from_q
from eos.analytics.estimators.dcc import DCCGARCH
from eos.analytics.forecasters.base import PathForecaster
from eos.analytics.forecasters.dcc_filter import DCCFilterForecaster


def _simulate_dcc(
    *, n: int, alpha: float, beta: float, q_bar: np.ndarray, seed: int,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n_assets = q_bar.shape[0]
    q = q_bar.copy()
    rets = np.zeros((n, n_assets))
    for t in range(n):
        r = correlation_from_q(q)
        rets[t] = rng.multivariate_normal(np.zeros(n_assets), r) * 0.01
        z_t = rets[t] / 0.01
        q = cdcc_step(q, z_t, q_bar=q_bar, alpha=alpha, beta=beta)
    idx = pd.date_range("2024-01-01", periods=n, freq="1min", tz="UTC")
    cols = [f"S{i}" for i in range(n_assets)]
    return pd.DataFrame(rets, index=idx, columns=cols)


def test_dcc_filter_satisfies_path_forecaster_protocol() -> None:
    pf: PathForecaster = DCCFilterForecaster()
    assert isinstance(pf, PathForecaster)


def test_forecast_path_yields_one_per_observation() -> None:
    q_bar = np.array([[1.0, 0.3], [0.3, 1.0]])
    rets = _simulate_dcc(n=2000, alpha=0.04, beta=0.92, q_bar=q_bar, seed=0)
    train, test = rets.iloc[:1500], rets.iloc[1500:]
    fit = DCCGARCH().fit(train)
    out = list(DCCFilterForecaster().forecast_path(fit, test))
    assert len(out) == len(test)
    for ts, cov in out:
        assert isinstance(ts, pd.Timestamp)
        assert cov.shape == (2, 2)
        assert list(cov.columns) == list(fit.covariance.columns)


def test_forecast_path_first_prediction_is_pd() -> None:
    q_bar = np.array([[1.0, 0.3], [0.3, 1.0]])
    rets = _simulate_dcc(n=1500, alpha=0.04, beta=0.92, q_bar=q_bar, seed=1)
    train, test = rets.iloc[:1000], rets.iloc[1000:1010]
    fit = DCCGARCH().fit(train)
    first_ts, first_cov = next(DCCFilterForecaster().forecast_path(fit, test))
    assert first_ts == test.index[0]
    eigs = np.linalg.eigvalsh(first_cov.to_numpy())
    assert (eigs > 0).all()


def test_forecast_path_is_deterministic() -> None:
    q_bar = np.array([[1.0, 0.3], [0.3, 1.0]])
    rets = _simulate_dcc(n=1500, alpha=0.04, beta=0.92, q_bar=q_bar, seed=2)
    train, test = rets.iloc[:1000], rets.iloc[1000:1100]
    fit = DCCGARCH().fit(train)
    out_a = [c.copy() for _, c in DCCFilterForecaster().forecast_path(fit, test)]
    out_b = [c.copy() for _, c in DCCFilterForecaster().forecast_path(fit, test)]
    for a, b in zip(out_a, out_b, strict=True):
        pd.testing.assert_frame_equal(a, b)


def test_forecast_path_all_predictions_pd() -> None:
    q_bar = np.array([[1.0, 0.3], [0.3, 1.0]])
    rets = _simulate_dcc(n=1500, alpha=0.04, beta=0.92, q_bar=q_bar, seed=3)
    train, test = rets.iloc[:1000], rets.iloc[1000:]
    fit = DCCGARCH().fit(train)
    for _ts, cov in DCCFilterForecaster().forecast_path(fit, test):
        eigs = np.linalg.eigvalsh(cov.to_numpy())
        assert (eigs > -1e-10).all()


def test_forecast_path_rejects_non_dcc_fit() -> None:
    @dataclass(frozen=True)
    class _OtherFit:
        covariance: pd.DataFrame
        correlation: pd.DataFrame
        n_obs: int

    cov = pd.DataFrame(np.eye(2), index=["A", "B"], columns=["A", "B"])
    other = _OtherFit(covariance=cov, correlation=cov, n_obs=10)
    obs = pd.DataFrame(
        np.zeros((3, 2)),
        index=pd.date_range("2024-01-01", periods=3, freq="1min", tz="UTC"),
        columns=["A", "B"],
    )
    with pytest.raises(TypeError, match="_FittedDCC"):
        list(DCCFilterForecaster().forecast_path(other, obs))  # type: ignore[arg-type]


def test_forecast_path_rejects_nan_observations() -> None:
    q_bar = np.array([[1.0, 0.3], [0.3, 1.0]])
    rets = _simulate_dcc(n=1500, alpha=0.04, beta=0.92, q_bar=q_bar, seed=4)
    train, test = rets.iloc[:1000], rets.iloc[1000:1010].copy()
    fit = DCCGARCH().fit(train)
    test.iloc[3, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        list(DCCFilterForecaster().forecast_path(fit, test))


def test_forecast_path_rejects_empty_observations() -> None:
    q_bar = np.array([[1.0, 0.3], [0.3, 1.0]])
    rets = _simulate_dcc(n=1500, alpha=0.04, beta=0.92, q_bar=q_bar, seed=5)
    fit = DCCGARCH().fit(rets.iloc[:1000])
    empty = rets.iloc[1000:1000]
    with pytest.raises(ValueError, match="non-empty"):
        list(DCCFilterForecaster().forecast_path(fit, empty))
