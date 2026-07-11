from dataclasses import dataclass

import pandas as pd

from eos.analytics.estimators.base import CovarianceEstimator, FittedCovariance


@dataclass(frozen=True)
class _DummyFit:
    covariance: pd.DataFrame
    correlation: pd.DataFrame
    n_obs: int


class _DummyEstimator:
    def fit(self, returns: pd.DataFrame) -> _DummyFit:
        del returns
        cov = pd.DataFrame(
            [[1.0, 0.0], [0.0, 1.0]], index=["A", "B"], columns=["A", "B"],
        )
        return _DummyFit(covariance=cov, correlation=cov, n_obs=10)


def test_estimator_protocol_is_satisfied_structurally() -> None:
    est: CovarianceEstimator = _DummyEstimator()
    assert isinstance(est, CovarianceEstimator)


def test_fitted_covariance_protocol_is_satisfied_structurally() -> None:
    fit: FittedCovariance = _DummyEstimator().fit(pd.DataFrame())
    assert isinstance(fit, FittedCovariance)
    assert fit.n_obs == 10
    assert fit.covariance.shape == (2, 2)
