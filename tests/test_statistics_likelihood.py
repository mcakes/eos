import numpy as np
import pandas as pd
import pytest
from scipy.stats import multivariate_normal

from eos.analytics.evaluation.likelihood import gaussian_log_likelihood


def _cov() -> pd.DataFrame:
    return pd.DataFrame(
        [[1.0, 0.3], [0.3, 1.0]], index=["A", "B"], columns=["A", "B"],
    )


def test_loglik_matches_scipy_on_pd_input() -> None:
    cov = _cov()
    obs = np.array([0.1, -0.2])
    expected = float(
        multivariate_normal.logpdf(obs, mean=np.zeros(2), cov=cov.to_numpy())
    )
    assert gaussian_log_likelihood(cov, obs) == pytest.approx(expected, rel=1e-10)


def test_loglik_handles_marginally_non_pd_via_jitter() -> None:
    cov = pd.DataFrame(
        [[1.0, 1.0 + 1e-13], [1.0 + 1e-13, 1.0]],
        index=["A", "B"], columns=["A", "B"],
    )
    obs = np.array([0.0, 0.0])
    val = gaussian_log_likelihood(cov, obs)
    assert np.isfinite(val)


def test_loglik_rejects_far_from_pd() -> None:
    cov = pd.DataFrame(
        [[1.0, 2.0], [2.0, 1.0]], index=["A", "B"], columns=["A", "B"],
    )
    obs = np.array([0.0, 0.0])
    with pytest.raises(ValueError, match="positive"):
        gaussian_log_likelihood(cov, obs)


def test_loglik_rejects_observation_shape_mismatch() -> None:
    cov = _cov()
    with pytest.raises(ValueError, match="length"):
        gaussian_log_likelihood(cov, np.array([0.0, 0.0, 0.0]))
