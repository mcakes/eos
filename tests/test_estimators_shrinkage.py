import numpy as np
import pandas as pd
import pytest

from eos.analytics.estimators.base import CovarianceEstimator, FittedCovariance
from eos.analytics.estimators.shrinkage import LedoitWolfCovariance


def _sim_returns(cov: np.ndarray, n: int = 5_000, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    samples = rng.multivariate_normal(mean=np.zeros(cov.shape[0]), cov=cov, size=n)
    cols = [f"S{i}" for i in range(cov.shape[0])]
    idx = pd.date_range("2024-01-01", periods=n, freq="1min", tz="UTC")
    return pd.DataFrame(samples, columns=cols, index=idx)


def test_lw_satisfies_estimator_protocol() -> None:
    est: CovarianceEstimator = LedoitWolfCovariance()
    assert isinstance(est, CovarianceEstimator)


def test_lw_fit_is_psd() -> None:
    rets = _sim_returns(np.array([[1.0, 0.5], [0.5, 1.0]]))
    fit = LedoitWolfCovariance().fit(rets)
    eigs = np.linalg.eigvalsh(fit.covariance.to_numpy())
    assert (eigs > -1e-10).all()


def test_lw_shrinkage_in_unit_interval() -> None:
    rets = _sim_returns(np.eye(5), n=200)
    fit = LedoitWolfCovariance().fit(rets)
    assert 0.0 <= fit.shrinkage_ <= 1.0


def test_lw_recovers_cov_with_enough_data() -> None:
    target = np.array([[1.0, 0.5], [0.5, 1.0]])
    rets = _sim_returns(target, n=20_000)
    fit = LedoitWolfCovariance().fit(rets)
    np.testing.assert_allclose(fit.covariance.to_numpy(), target, atol=0.1)


def test_lw_preserves_symbol_index() -> None:
    rets = _sim_returns(np.eye(3))
    fit = LedoitWolfCovariance().fit(rets)
    assert list(fit.covariance.columns) == ["S0", "S1", "S2"]
    assert list(fit.correlation.index) == ["S0", "S1", "S2"]


def test_lw_satisfies_fitted_covariance_protocol() -> None:
    rets = _sim_returns(np.eye(2))
    fit: FittedCovariance = LedoitWolfCovariance().fit(rets)
    assert isinstance(fit, FittedCovariance)


def test_lw_rejects_empty() -> None:
    with pytest.raises(ValueError, match="non-empty"):
        LedoitWolfCovariance().fit(pd.DataFrame(columns=["A", "B"]))
