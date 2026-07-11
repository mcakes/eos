import numpy as np
import pytest
from scipy.stats import norm

from eos.analytics.copulas.gaussian import GaussianCopula
from eos.analytics.copulas.student_t import StudentTCopula
from eos.analytics.density.empirical.kde2d import KDE2DResult
from eos.analytics.density.empirical.residual import copula_residual_grid, density_residual_grid
from eos.analytics.density.pairwise import BivariateDensityForecast


def test_copula_residual_well_specified_is_centered_near_zero() -> None:
    rng = np.random.default_rng(0)
    c = GaussianCopula(rho=0.7)
    uv = c.sample(5000, rng)
    x = norm.ppf(uv[:, 0])
    y = norm.ppf(uv[:, 1])
    result = copula_residual_grid(x, y, c, gridsize=32)
    assert isinstance(result, KDE2DResult)
    assert result.grid.shape == (32, 32)
    interior = result.grid[8:24, 8:24]
    assert abs(float(interior.mean())) < 0.05
    assert float(np.abs(interior).max()) < 0.5


def test_copula_residual_misspecified_shows_positive_corners() -> None:
    rng = np.random.default_rng(1)
    t = StudentTCopula(rho=0.7, df=4.0)
    uv = t.sample(8000, rng)
    x = norm.ppf(uv[:, 0])
    y = norm.ppf(uv[:, 1])
    model = GaussianCopula(rho=0.7)
    result = copula_residual_grid(x, y, model, gridsize=32)
    n = result.grid.shape[0]
    lower_left = float(result.grid[:n // 6, :n // 6].mean())
    upper_right = float(result.grid[-n // 6:, -n // 6:].mean())
    centre = float(result.grid[n // 3:2 * n // 3, n // 3:2 * n // 3].mean())
    assert lower_left > centre
    assert upper_right > centre


def test_copula_residual_grid_spans_unit_square() -> None:
    rng = np.random.default_rng(2)
    c = GaussianCopula(rho=0.3)
    uv = c.sample(1000, rng)
    x = norm.ppf(uv[:, 0])
    y = norm.ppf(uv[:, 1])
    result = copula_residual_grid(x, y, c, gridsize=24)
    assert result.x_edges[0] == pytest.approx(0.0, abs=1e-12)
    assert result.x_edges[-1] == pytest.approx(1.0, abs=1e-12)


def test_density_residual_well_specified_is_near_zero() -> None:
    rng = np.random.default_rng(10)
    forecast = BivariateDensityForecast(
        symbol_a="A", symbol_b="B",
        mu_a=0.0, mu_b=0.0, sigma_a=1.0, sigma_b=1.0,
        copula=GaussianCopula(rho=0.5),
    )
    samples = forecast.sample(5000, rng)
    result = density_residual_grid(samples[:, 0], samples[:, 1], forecast, gridsize=48)
    assert isinstance(result, KDE2DResult)
    assert result.grid.shape == (48, 48)
    # Interior log-residual mean should be near zero
    interior = result.grid[12:36, 12:36]
    assert abs(float(interior.mean())) < 0.10


def test_density_residual_misspecified_shows_positive_corners() -> None:
    rng = np.random.default_rng(11)
    true_forecast = BivariateDensityForecast(
        symbol_a="A", symbol_b="B",
        mu_a=0.0, mu_b=0.0, sigma_a=1.0, sigma_b=1.0,
        copula=StudentTCopula(rho=0.7, df=4.0),
    )
    samples = true_forecast.sample(8000, rng)
    model_forecast = BivariateDensityForecast(
        symbol_a="A", symbol_b="B",
        mu_a=0.0, mu_b=0.0, sigma_a=1.0, sigma_b=1.0,
        copula=GaussianCopula(rho=0.7),
    )
    result = density_residual_grid(samples[:, 0], samples[:, 1], model_forecast, gridsize=48)
    n = result.grid.shape[0]
    lower_left = float(result.grid[:n // 6, :n // 6].mean())
    upper_right = float(result.grid[-n // 6:, -n // 6:].mean())
    centre = float(result.grid[n // 3:2 * n // 3, n // 3:2 * n // 3].mean())
    assert lower_left > centre
    assert upper_right > centre
