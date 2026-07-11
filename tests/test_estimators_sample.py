import numpy as np
import pandas as pd
import pytest

from eos.analytics.estimators.base import CovarianceEstimator, FittedCovariance
from eos.analytics.estimators.sample import SampleCovariance


def _sim_returns(cov: np.ndarray, n: int = 10_000, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    samples = rng.multivariate_normal(mean=np.zeros(cov.shape[0]), cov=cov, size=n)
    cols = [f"S{i}" for i in range(cov.shape[0])]
    idx = pd.date_range("2024-01-01", periods=n, freq="1min", tz="UTC")
    return pd.DataFrame(samples, columns=cols, index=idx)


def test_sample_estimator_satisfies_protocol() -> None:
    est: CovarianceEstimator = SampleCovariance()
    assert isinstance(est, CovarianceEstimator)


def test_sample_recovers_population_cov_within_tolerance() -> None:
    target = np.array([[1.0, 0.4], [0.4, 1.0]])
    rets = _sim_returns(target)
    fit = SampleCovariance().fit(rets)
    np.testing.assert_allclose(fit.covariance.to_numpy(), target, atol=0.05)


def test_sample_returns_correlation_with_unit_diagonal() -> None:
    target = np.array([[4.0, 1.0], [1.0, 1.0]])
    rets = _sim_returns(target, n=20_000)
    fit = SampleCovariance().fit(rets)
    np.testing.assert_allclose(np.diag(fit.correlation.to_numpy()), [1.0, 1.0], atol=1e-12)
    assert fit.correlation.iloc[0, 1] == pytest.approx(0.5, abs=0.05)


def test_sample_n_obs_matches_input_rows() -> None:
    rets = _sim_returns(np.eye(3), n=500)
    fit = SampleCovariance().fit(rets)
    assert fit.n_obs == 500


def test_sample_preserves_symbol_index() -> None:
    rets = _sim_returns(np.eye(3))
    fit = SampleCovariance().fit(rets)
    assert list(fit.covariance.columns) == ["S0", "S1", "S2"]
    assert list(fit.covariance.index) == ["S0", "S1", "S2"]


def test_sample_rejects_empty_input() -> None:
    empty = pd.DataFrame(columns=["A", "B"])
    with pytest.raises(ValueError, match="non-empty"):
        SampleCovariance().fit(empty)


def test_fit_satisfies_fitted_covariance_protocol() -> None:
    rets = _sim_returns(np.eye(2))
    fit: FittedCovariance = SampleCovariance().fit(rets)
    assert isinstance(fit, FittedCovariance)
