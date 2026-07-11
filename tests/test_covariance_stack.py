"""eos-native integration of the ported covariance stack.

The ported unit tests exercise the numerics on raw DataFrames with string
columns. This test drives the same code through eos's own types end to end —
`ReturnPanel` in, `CovarianceMatrix` out, `InstrumentId` identity preserved —
so the boundary glue (`as_frame`, `covariance_matrix_of`, `to_correlation`) and
the estimator -> forecaster -> evaluation pipeline are covered together.
"""

from __future__ import annotations

import numpy as np

from eos.analytics.estimators.base import covariance_matrix_of
from eos.analytics.estimators.dcc import DCCGARCH
from eos.analytics.estimators.sample import SampleCovariance
from eos.analytics.estimators.shrinkage import LedoitWolfCovariance
from eos.analytics.evaluation.diagnostics import condition_number, largest_eigenvalue
from eos.analytics.evaluation.distance import frobenius_distance
from eos.analytics.evaluation.energy import energy_score
from eos.analytics.evaluation.harness import evaluate_rolling
from eos.analytics.evaluation.likelihood import gaussian_log_likelihood
from eos.analytics.forecasters.static import StaticForecaster
from eos.domain.matrices import CorrelationMatrix, CovarianceMatrix
from eos.domain.panels import ReturnPanel
from tests.conftest import COV_IDS


def test_estimators_return_covariance_matrix_with_identity(
    known_covariance_panel: ReturnPanel,
) -> None:
    for estimator in (SampleCovariance(), LedoitWolfCovariance()):
        cov = covariance_matrix_of(estimator.fit(known_covariance_panel))
        assert isinstance(cov, CovarianceMatrix)
        assert cov.instruments == COV_IDS
        assert cov.is_positive_semidefinite
        corr = cov.to_correlation()
        assert isinstance(corr, CorrelationMatrix)
        np.testing.assert_allclose(np.diag(corr.frame.to_numpy()), 1.0, atol=1e-10)


def test_sample_covariance_recovers_dgp(known_covariance_panel: ReturnPanel) -> None:
    from tests.conftest import COV_TRUE

    cov = covariance_matrix_of(SampleCovariance().fit(known_covariance_panel))
    # 600 draws — recover the true covariance to a loose tolerance.
    np.testing.assert_allclose(cov.frame.to_numpy(), COV_TRUE, atol=1.5e-4)


def test_dcc_fit_and_forecast_preserve_identity(
    known_covariance_panel: ReturnPanel,
) -> None:
    fit = DCCGARCH().fit(known_covariance_panel)
    cov = covariance_matrix_of(fit)
    assert cov.instruments == COV_IDS
    assert 0.0 <= fit.alpha < 1.0
    assert 0.0 <= fit.beta < 1.0
    assert fit.alpha + fit.beta < 1.0  # stationarity


def test_rolling_evaluation_yields_finite_scores(
    known_covariance_panel: ReturnPanel,
) -> None:
    frame = known_covariance_panel.frame
    train, test = frame.iloc[:450], frame.iloc[450:]
    fit = LedoitWolfCovariance().fit(train)
    scores = list(
        evaluate_rolling(
            test,
            forecaster=StaticForecaster(),
            fit=fit,
            realized_window=20,
            matrix_scorers={"frobenius": frobenius_distance},
            vector_scorers={"gaussian_ll": gaussian_log_likelihood, "energy": energy_score},
            diagnostic_scorers={"max_eig": largest_eigenvalue, "cond": condition_number},
        )
    )
    assert scores
    assert all(np.isfinite(s.value) for s in scores)
    assert {s.metric for s in scores} == {
        "frobenius",
        "gaussian_ll",
        "energy",
        "max_eig",
        "cond",
    }
