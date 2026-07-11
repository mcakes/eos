import numpy as np
import pytest

from eos.analytics.density.empirical.copula import empirical_copula
from eos.analytics.density.empirical.kde2d import KDE2DResult


def test_empirical_copula_returns_kde2d_result_on_unit_square() -> None:
    rng = np.random.default_rng(0)
    x = rng.standard_normal(1000)
    y = rng.standard_normal(1000)
    result = empirical_copula(x, y, gridsize=32)
    assert isinstance(result, KDE2DResult)
    assert result.grid.shape == (32, 32)
    assert result.x_edges[0] == pytest.approx(0.0, abs=1e-12)
    assert result.x_edges[-1] == pytest.approx(1.0, abs=1e-12)
    assert result.y_edges[0] == pytest.approx(0.0, abs=1e-12)
    assert result.y_edges[-1] == pytest.approx(1.0, abs=1e-12)


def test_empirical_copula_independent_data_has_flat_marginals() -> None:
    rng = np.random.default_rng(1)
    x = rng.standard_normal(5000)
    y = rng.standard_normal(5000)
    result = empirical_copula(x, y, gridsize=48)
    interior = slice(8, 40)
    col_sums = result.grid[interior, :].sum(axis=0)[interior]
    row_sums = result.grid[:, interior].sum(axis=1)[interior]
    x_idx = np.arange(col_sums.size)
    col_slope = np.polyfit(x_idx, col_sums, 1)[0]
    row_slope = np.polyfit(x_idx, row_sums, 1)[0]
    assert abs(col_slope) < 0.05 * col_sums.mean()
    assert abs(row_slope) < 0.05 * row_sums.mean()


def test_empirical_copula_independent_data_density_near_one_in_interior() -> None:
    rng = np.random.default_rng(2)
    x = rng.standard_normal(5000)
    y = rng.standard_normal(5000)
    result = empirical_copula(x, y, gridsize=48)
    interior = result.grid[10:38, 10:38]
    assert interior.mean() == pytest.approx(1.0, rel=0.15)


def test_empirical_copula_strong_dependence_concentrates_on_diagonal() -> None:
    # Near-perfect dependence (y = x + tiny noise). Exact collinearity would
    # produce a singular covariance matrix that scipy.stats.gaussian_kde
    # cannot fit; real data never has that either, so we don't try to
    # handle the pathological case.
    rng = np.random.default_rng(3)
    x = rng.standard_normal(2000)
    y = x + rng.standard_normal(2000) * 1e-3
    result = empirical_copula(x, y, gridsize=32)
    n = result.grid.shape[0]
    diag_mass = 0.0
    off_mass = 0.0
    for i in range(n):
        for j in range(n):
            cell = float(result.grid[i, j])
            if abs(i - j) <= 1:
                diag_mass += cell
            elif abs(i - j) >= 4:
                off_mass += cell
    assert off_mass < 0.30 * diag_mass


def test_empirical_copula_rejects_invalid_input() -> None:
    with pytest.raises(ValueError):
        empirical_copula(np.array([0.0, 1.0]), np.array([0.0]))
    with pytest.raises(ValueError):
        empirical_copula(np.array([1.0, 1.0]), np.array([1.0, 1.0]))
