import numpy as np
import pandas as pd
import pytest

from eos.analytics.estimators._cdcc_recursion import cdcc_step, correlation_from_q
from eos.analytics.estimators.base import CovarianceEstimator, FittedCovariance
from eos.analytics.estimators.dcc import DCCGARCH


def _simulate_dcc(
    *, n: int, alpha: float, beta: float, q_bar: np.ndarray, seed: int,
) -> pd.DataFrame:
    """Simulate a 2-asset cDCC return path with constant unit variance per
    instrument (so the GARCH(1,1) marginals just see iid scaling)."""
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


def test_dccgarch_satisfies_estimator_protocol() -> None:
    est: CovarianceEstimator = DCCGARCH()
    assert isinstance(est, CovarianceEstimator)


def test_dccgarch_recovers_alpha_beta_from_synthetic_dcc() -> None:
    q_bar = np.array([[1.0, 0.4], [0.4, 1.0]])
    rets = _simulate_dcc(n=4000, alpha=0.05, beta=0.9, q_bar=q_bar, seed=0)
    fit = DCCGARCH().fit(rets)
    assert fit.alpha == pytest.approx(0.05, abs=0.05)
    assert fit.beta == pytest.approx(0.9, abs=0.1)


def test_dccgarch_fit_satisfies_fitted_covariance_protocol() -> None:
    q_bar = np.array([[1.0, 0.3], [0.3, 1.0]])
    rets = _simulate_dcc(n=2000, alpha=0.04, beta=0.92, q_bar=q_bar, seed=1)
    fit: FittedCovariance = DCCGARCH().fit(rets)
    assert isinstance(fit, FittedCovariance)
    assert fit.covariance.shape == (2, 2)
    assert list(fit.covariance.columns) == ["S0", "S1"]


def test_dccgarch_fit_carries_state_for_filter_forecaster() -> None:
    q_bar = np.array([[1.0, 0.3], [0.3, 1.0]])
    rets = _simulate_dcc(n=2000, alpha=0.04, beta=0.92, q_bar=q_bar, seed=2)
    fit = DCCGARCH().fit(rets)
    assert fit.q_bar.shape == (2, 2)
    assert fit.q_last.shape == (2, 2)
    assert fit.h_last.shape == (2,)
    assert fit.z_last.shape == (2,)
    assert len(fit.marginal_params) == 2
    assert fit.symbols == ("S0", "S1")
    assert fit.n_obs == 2000


def test_dccgarch_returns_pd_covariance() -> None:
    q_bar = np.array([[1.0, 0.3], [0.3, 1.0]])
    rets = _simulate_dcc(n=1000, alpha=0.04, beta=0.92, q_bar=q_bar, seed=3)
    fit = DCCGARCH().fit(rets)
    eigs = np.linalg.eigvalsh(fit.covariance.to_numpy())
    assert (eigs > 0).all()


def test_dccgarch_rejects_too_few_observations() -> None:
    rets = pd.DataFrame(
        np.random.default_rng(0).standard_normal((30, 2)),
        index=pd.date_range("2024-01-01", periods=30, freq="1min", tz="UTC"),
        columns=["A", "B"],
    )
    with pytest.raises(ValueError, match="observations"):
        DCCGARCH().fit(rets)


def test_dccgarch_rejects_nan_inputs() -> None:
    arr = np.zeros((1000, 2))
    arr[5, 0] = np.nan
    rets = pd.DataFrame(
        arr,
        index=pd.date_range("2024-01-01", periods=1000, freq="1min", tz="UTC"),
        columns=["A", "B"],
    )
    with pytest.raises(ValueError, match="finite"):
        DCCGARCH().fit(rets)
