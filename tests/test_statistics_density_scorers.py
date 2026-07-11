import numpy as np
import pytest
from scipy.stats import norm

from eos.analytics.copulas.gaussian import GaussianCopula
from eos.analytics.copulas.student_t import StudentTCopula
from eos.analytics.density.pairwise import BivariateDensityForecast
from eos.analytics.evaluation.density_energy import energy_score_density
from eos.analytics.evaluation.density_likelihood import (
    joint_log_likelihood,
    marginal_log_likelihood,
)
from eos.analytics.evaluation.diagnostics_density import lower_tail_dep


def _forecast(rho: float = 0.4) -> BivariateDensityForecast:
    return BivariateDensityForecast(
        symbol_a="A", symbol_b="B",
        mu_a=0.0, mu_b=0.0, sigma_a=0.02, sigma_b=0.03,
        copula=GaussianCopula(rho=rho),
    )


def test_joint_log_likelihood_matches_forecast_logpdf() -> None:
    f = _forecast()
    obs = np.array([0.01, -0.005])
    assert joint_log_likelihood(f, obs) == pytest.approx(
        f.logpdf(float(obs[0]), float(obs[1])), rel=1e-12,
    )


def test_joint_equals_sum_of_marginal_and_copula_log_likelihood() -> None:
    f = _forecast(rho=0.3)
    obs = np.array([0.005, -0.01])
    marg_a = float(norm.logpdf(obs[0], loc=f.mu_a, scale=f.sigma_a))
    marg_b = float(norm.logpdf(obs[1], loc=f.mu_b, scale=f.sigma_b))
    joint = joint_log_likelihood(f, obs)
    copula_term = joint - marg_a - marg_b
    assert copula_term == pytest.approx(
        f.copula.logpdf_uv(
            float(norm.cdf(obs[0] / f.sigma_a)),
            float(norm.cdf(obs[1] / f.sigma_b)),
        ),
        rel=1e-10,
    )


def test_marginal_log_likelihood_independent_of_copula() -> None:
    f1 = _forecast(rho=0.0)
    f2 = _forecast(rho=0.7)
    obs = np.array([0.01, -0.005])
    assert marginal_log_likelihood(f1, obs, leg="a") == pytest.approx(
        marginal_log_likelihood(f2, obs, leg="a"),
    )
    assert marginal_log_likelihood(f1, obs, leg="b") == pytest.approx(
        marginal_log_likelihood(f2, obs, leg="b"),
    )


def test_joint_log_likelihood_rejects_wrong_shape() -> None:
    f = _forecast()
    with pytest.raises(ValueError, match="length 2"):
        joint_log_likelihood(f, np.array([0.01]))


def test_energy_score_is_finite_and_lower_when_obs_near_mean() -> None:
    f = _forecast()
    rng = np.random.default_rng(0)
    e_near = energy_score_density(
        f, np.array([0.0, 0.0]), n_samples=500, rng=rng,
    )
    e_far = energy_score_density(
        f, np.array([0.1, 0.1]), n_samples=500,
        rng=np.random.default_rng(0),
    )
    assert np.isfinite(e_near) and np.isfinite(e_far)
    assert e_near < e_far


def test_energy_score_rejects_wrong_shape() -> None:
    f = _forecast()
    rng = np.random.default_rng(0)
    with pytest.raises(ValueError, match="length 2"):
        energy_score_density(f, np.array([0.01]), n_samples=100, rng=rng)


def test_lower_tail_dep_zero_for_gaussian() -> None:
    f = _forecast()
    assert lower_tail_dep(f) == 0.0


def test_lower_tail_dep_positive_for_student_t() -> None:
    f = BivariateDensityForecast(
        symbol_a="A", symbol_b="B",
        mu_a=0.0, mu_b=0.0, sigma_a=0.02, sigma_b=0.03,
        copula=StudentTCopula(rho=0.5, df=5.0),
    )
    assert lower_tail_dep(f) > 0.0
