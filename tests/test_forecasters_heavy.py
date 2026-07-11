import numpy as np
import pandas as pd
import pytest

from eos.analytics.estimators.base import CovarianceEstimator, FittedCovariance
from eos.analytics.forecasters._heavy_recursion import heavy_step
from eos.analytics.forecasters.heavy import HEAVYForecaster, _FittedHEAVY


def _simulate(
    *, n: int = 60, p: int = 2, seed: int = 0,
) -> tuple[pd.DataFrame, list[tuple[pd.Timestamp, pd.DataFrame]]]:
    rng = np.random.default_rng(seed)
    h_bar = np.array([[1.0, 0.3], [0.3, 1.0]]) * 1e-4 if p == 2 else np.eye(p) * 1e-4
    h_t = h_bar.copy()
    cols = [f"S{i}" for i in range(p)]
    rets = np.empty((n, p))
    rc_pairs: list[tuple[pd.Timestamp, pd.DataFrame]] = []
    for t in range(n):
        r = rng.multivariate_normal(np.zeros(p), h_t)
        rets[t] = r
        rc_arr = np.outer(r, r)
        rc_pairs.append(
            (pd.Timestamp("2024-01-02", tz="UTC") + pd.Timedelta(days=t),
             pd.DataFrame(rc_arr, index=cols, columns=cols)),
        )
        h_t = heavy_step(h_t, rc_arr, target=h_bar, alpha=0.05, beta=0.9)
    idx = pd.date_range("2024-01-02", periods=n, freq="1D", tz="UTC")
    return pd.DataFrame(rets, index=idx, columns=cols), rc_pairs


def test_fit_returns_fitted_heavy() -> None:
    daily, rc = _simulate(n=60)
    fit = HEAVYForecaster().fit(daily, rc)
    assert isinstance(fit, _FittedHEAVY)
    assert fit.alpha_h >= 0
    assert fit.beta_h >= 0
    assert fit.alpha_m >= 0
    assert fit.beta_m >= 0
    assert fit.h_last.shape == (2, 2)
    assert fit.m_last.shape == (2, 2)
    assert fit.symbols == ("S0", "S1")
    assert fit.n_obs == 60


def test_fitted_heavy_satisfies_protocols() -> None:
    daily, rc = _simulate(n=60)
    est: CovarianceEstimator | None = None
    del est  # constructor isn't an Estimator (different fit signature)
    fit: FittedCovariance = HEAVYForecaster().fit(daily, rc)
    assert isinstance(fit, FittedCovariance)
    assert fit.covariance.shape == (2, 2)
    assert list(fit.covariance.columns) == ["S0", "S1"]


def test_forecast_h_returns_pd_dataframe() -> None:
    daily, rc = _simulate(n=60)
    fit = HEAVYForecaster().fit(daily, rc)
    h_pred = HEAVYForecaster().forecast_h(fit)
    assert isinstance(h_pred, pd.DataFrame)
    assert h_pred.shape == (2, 2)
    eigs = np.linalg.eigvalsh(h_pred.to_numpy())
    assert (eigs > -1e-10).all()


def test_forecast_m_returns_pd_dataframe() -> None:
    daily, rc = _simulate(n=60)
    fit = HEAVYForecaster().fit(daily, rc)
    m_pred = HEAVYForecaster().forecast_m(fit)
    assert isinstance(m_pred, pd.DataFrame)
    assert m_pred.shape == (2, 2)
    eigs = np.linalg.eigvalsh(m_pred.to_numpy())
    assert (eigs > -1e-10).all()


def test_update_extends_history_and_rolls_state() -> None:
    daily, rc = _simulate(n=60)
    fit = HEAVYForecaster().fit(daily, rc)
    cols = list(fit.symbols)
    new_ret = pd.Series([0.001, -0.001], index=cols)
    new_rc = pd.DataFrame(
        np.outer(new_ret.to_numpy(), new_ret.to_numpy()),
        index=cols, columns=cols,
    )
    new_fit = HEAVYForecaster().update(fit, new_ret, new_rc)
    assert new_fit.n_obs == 61
    assert new_fit.rc_history.shape == (61, 2, 2)
    # Coefficients held fixed
    assert new_fit.alpha_h == fit.alpha_h
    assert new_fit.beta_h == fit.beta_h
    assert new_fit.alpha_m == fit.alpha_m
    assert new_fit.beta_m == fit.beta_m
    # State has rolled forward
    assert not np.allclose(new_fit.h_last, fit.h_last)


def test_fit_rejects_length_mismatch() -> None:
    daily, rc = _simulate(n=60)
    with pytest.raises(ValueError, match="length"):
        HEAVYForecaster().fit(daily.iloc[:30], rc)


def test_fit_rejects_too_short_series() -> None:
    daily, rc = _simulate(n=8)  # below MIN_OBS=10
    with pytest.raises(ValueError, match=r"too short|observations"):
        HEAVYForecaster().fit(daily, rc)


def test_fit_rejects_inconsistent_rc_shape() -> None:
    daily, rc = _simulate(n=30)
    cols3 = ["A", "B", "C"]
    bad_rc = list(rc)
    bad_rc[5] = (
        bad_rc[5][0],
        pd.DataFrame(np.eye(3), index=cols3, columns=cols3),
    )
    with pytest.raises(ValueError, match=r"shape|columns"):
        HEAVYForecaster().fit(daily, bad_rc)


def test_fit_rejects_non_finite_values() -> None:
    daily, rc = _simulate(n=30)
    daily.iloc[5, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        HEAVYForecaster().fit(daily, rc)
