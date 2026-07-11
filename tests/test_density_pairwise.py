import numpy as np
import pytest
from scipy.stats import multivariate_normal, norm

from eos.analytics.copulas.gaussian import GaussianCopula
from eos.analytics.copulas.student_t import StudentTCopula
from eos.analytics.density.pairwise import BivariateDensityForecast


def _make_forecast(rho: float = 0.3) -> BivariateDensityForecast:
    return BivariateDensityForecast(
        symbol_a="A", symbol_b="B",
        mu_a=0.0, mu_b=0.0,
        sigma_a=0.02, sigma_b=0.03,
        copula=GaussianCopula(rho=rho),
    )


def test_bivariate_density_forecast_is_frozen() -> None:
    f = _make_forecast()
    with pytest.raises(AttributeError):
        f.mu_a = 1.0  # type: ignore[misc]


def test_logpdf_matches_sklar_decomposition() -> None:
    f = _make_forecast(rho=0.4)
    x, y = 0.01, -0.02
    u = float(norm.cdf((x - f.mu_a) / f.sigma_a))
    v = float(norm.cdf((y - f.mu_b) / f.sigma_b))
    log_marg = (
        float(norm.logpdf(x, loc=f.mu_a, scale=f.sigma_a))
        + float(norm.logpdf(y, loc=f.mu_b, scale=f.sigma_b))
    )
    expected = log_marg + f.copula.logpdf_uv(u, v)
    assert f.logpdf(x, y) == pytest.approx(expected, rel=1e-10)


def test_logpdf_gaussian_copula_collapses_to_bivariate_normal() -> None:
    rho = 0.5
    f = _make_forecast(rho=rho)
    cov = np.array([
        [f.sigma_a ** 2, rho * f.sigma_a * f.sigma_b],
        [rho * f.sigma_a * f.sigma_b, f.sigma_b ** 2],
    ])
    for x, y in [(0.0, 0.0), (0.01, -0.005), (-0.02, 0.03)]:
        expected = multivariate_normal.logpdf(
            [x, y], mean=[f.mu_a, f.mu_b], cov=cov,
        )
        assert f.logpdf(x, y) == pytest.approx(expected, rel=1e-9, abs=1e-12)


def test_sample_returns_correct_shape_and_finite() -> None:
    f = _make_forecast()
    rng = np.random.default_rng(0)
    samples = f.sample(1000, rng)
    assert samples.shape == (1000, 2)
    assert np.isfinite(samples).all()


def test_sample_empirical_cov_matches_implied_cov_for_gaussian() -> None:
    f = _make_forecast(rho=0.4)
    rng = np.random.default_rng(11)
    samples = f.sample(50_000, rng)
    emp_cov = np.cov(samples, rowvar=False)
    expected = np.array([
        [f.sigma_a ** 2, 0.4 * f.sigma_a * f.sigma_b],
        [0.4 * f.sigma_a * f.sigma_b, f.sigma_b ** 2],
    ])
    np.testing.assert_allclose(emp_cov, expected, rtol=0.05, atol=1e-6)


def test_marginal_quantile_inverts_marginal_cdf() -> None:
    f = _make_forecast()
    for q in [0.1, 0.5, 0.9]:
        x_a = f.marginal_quantile("a", q)
        x_b = f.marginal_quantile("b", q)
        assert x_a == pytest.approx(
            f.mu_a + f.sigma_a * float(norm.ppf(q)), rel=1e-12, abs=1e-15,
        )
        assert x_b == pytest.approx(
            f.mu_b + f.sigma_b * float(norm.ppf(q)), rel=1e-12, abs=1e-15,
        )


def test_implied_covariance_via_sampling_for_student_t() -> None:
    f = BivariateDensityForecast(
        symbol_a="A", symbol_b="B",
        mu_a=0.0, mu_b=0.0, sigma_a=0.02, sigma_b=0.03,
        copula=StudentTCopula(rho=0.5, df=8.0),
    )
    rng = np.random.default_rng(13)
    cov = f.implied_covariance(rng=rng, n_samples=50_000)
    assert cov.shape == (2, 2)
    assert cov[0, 0] > 0 and cov[1, 1] > 0
    assert cov[0, 1] == pytest.approx(cov[1, 0])


def test_logpdf_rejects_non_finite_inputs() -> None:
    f = _make_forecast()
    with pytest.raises(ValueError, match="finite"):
        f.logpdf(float("nan"), 0.0)


def test_sample_rejects_non_positive_n() -> None:
    f = _make_forecast()
    rng = np.random.default_rng(0)
    with pytest.raises(ValueError, match="positive"):
        f.sample(0, rng)
