import numpy as np
import pandas as pd
import pytest

from eos.analytics.estimators.base import CovarianceEstimator, FittedCovariance
from eos.analytics.estimators.realized_kernel import RealizedKernelCovariance


def _returns(n: int = 200, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2024-01-02 09:30", periods=n, freq="1min", tz="UTC")
    return pd.DataFrame(
        rng.normal(0, 0.01, size=(n, 3)),
        index=idx,
        columns=["A", "B", "C"],
    )


def test_satisfies_estimator_protocol() -> None:
    est: CovarianceEstimator = RealizedKernelCovariance()
    assert isinstance(est, CovarianceEstimator)


def test_fit_satisfies_fitted_covariance_protocol() -> None:
    fit: FittedCovariance = RealizedKernelCovariance().fit(_returns())
    assert isinstance(fit, FittedCovariance)


def test_fit_populates_diagnostics() -> None:
    rets = _returns(n=200)
    fit = RealizedKernelCovariance().fit(rets)
    assert fit.kernel_name == "parzen"
    assert fit.n_obs == 200
    assert fit.bandwidth_used >= 0
    assert fit.optimal_bandwidth == fit.bandwidth_used  # computed = used


def test_fit_with_manual_bandwidth_clears_optimal_field() -> None:
    rets = _returns()
    fit = RealizedKernelCovariance(bandwidth=7).fit(rets)
    assert fit.bandwidth_used == 7
    assert fit.optimal_bandwidth is None


def test_fit_returns_correlation_with_unit_diagonal() -> None:
    rets = _returns()
    fit = RealizedKernelCovariance(bandwidth=5).fit(rets)
    np.testing.assert_allclose(np.diag(fit.correlation.to_numpy()), [1.0, 1.0, 1.0])


def test_fit_preserves_symbol_index() -> None:
    rets = _returns()
    fit = RealizedKernelCovariance().fit(rets)
    assert list(fit.covariance.columns) == ["A", "B", "C"]
    assert list(fit.correlation.index) == ["A", "B", "C"]


def test_fit_propagates_validation_errors() -> None:
    rets = _returns()
    rets.iloc[0, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        RealizedKernelCovariance().fit(rets)
