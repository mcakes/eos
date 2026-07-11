import numpy as np
import pytest

from eos.analytics.density.empirical.kde2d import KDE2DResult, kde2d


def _sample_bivariate_normal(
    *, n: int, mu: tuple[float, float], sigma: tuple[float, float],
    rho: float, seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    cov = np.array([
        [sigma[0] ** 2, rho * sigma[0] * sigma[1]],
        [rho * sigma[0] * sigma[1], sigma[1] ** 2],
    ])
    samples = rng.multivariate_normal(mean=list(mu), cov=cov, size=n)
    return samples[:, 0], samples[:, 1]


def test_kde2d_returns_correct_shape() -> None:
    x, y = _sample_bivariate_normal(
        n=500, mu=(0.0, 0.0), sigma=(1.0, 1.0), rho=0.0, seed=0,
    )
    result = kde2d(x, y, gridsize=32)
    assert isinstance(result, KDE2DResult)
    assert result.grid.shape == (32, 32)
    assert result.x_edges.shape == (32,)
    assert result.y_edges.shape == (32,)
    assert result.n_obs == 500


def test_kde2d_integrates_to_approximately_one() -> None:
    x, y = _sample_bivariate_normal(
        n=2000, mu=(0.0, 0.0), sigma=(1.0, 1.0), rho=0.0, seed=1,
    )
    result = kde2d(x, y, gridsize=64)
    dx = float(result.x_edges[1] - result.x_edges[0])
    dy = float(result.y_edges[1] - result.y_edges[0])
    integral = float(result.grid.sum() * dx * dy)
    assert integral == pytest.approx(1.0, rel=0.02)


def test_kde2d_peak_near_true_mean() -> None:
    mu = (0.5, -0.3)
    x, y = _sample_bivariate_normal(
        n=5000, mu=mu, sigma=(1.0, 1.0), rho=0.0, seed=2,
    )
    result = kde2d(x, y, gridsize=64)
    i_peak, j_peak = np.unravel_index(np.argmax(result.grid), result.grid.shape)
    x_peak = float(result.x_edges[i_peak])
    y_peak = float(result.y_edges[j_peak])
    dx = float(result.x_edges[1] - result.x_edges[0])
    dy = float(result.y_edges[1] - result.y_edges[0])
    assert abs(x_peak - mu[0]) <= 2 * dx
    assert abs(y_peak - mu[1]) <= 2 * dy


def test_kde2d_marginal_matches_analytic_normal() -> None:
    x, y = _sample_bivariate_normal(
        n=5000, mu=(0.0, 0.0), sigma=(1.0, 1.0), rho=0.0, seed=3,
    )
    result = kde2d(x, y, gridsize=64)
    dy = float(result.y_edges[1] - result.y_edges[0])
    marginal_x = result.grid.sum(axis=1) * dy
    from scipy.stats import norm
    analytic = norm.pdf(result.x_edges, loc=0.0, scale=1.0)
    # Restrict to |x| < 1.5 — KDE has known boundary-bandwidth bias near the
    # tails (h^2 * f''(x)/2 ≈ 7% at |x|≈1.9 with Scott's rule at n=5000) that
    # would dominate the 10% budget. The central region is what this test is
    # really checking.
    central = np.abs(result.x_edges) < 1.5
    rel_err = np.abs(marginal_x[central] - analytic[central]) / analytic[central]
    assert rel_err.max() < 0.10


def test_kde2d_doubling_bandwidth_increases_implied_variance() -> None:
    x, y = _sample_bivariate_normal(
        n=2000, mu=(0.0, 0.0), sigma=(1.0, 1.0), rho=0.0, seed=4,
    )
    r1 = kde2d(x, y, gridsize=64, bw_scale=1.0)
    r2 = kde2d(x, y, gridsize=64, bw_scale=2.0)
    dx = float(r1.x_edges[1] - r1.x_edges[0])
    dy = float(r1.y_edges[1] - r1.y_edges[0])
    marg1 = r1.grid.sum(axis=1) * dy
    marg2 = r2.grid.sum(axis=1) * dy
    marg1 = marg1 / (marg1.sum() * dx)
    marg2 = marg2 / (marg2.sum() * dx)
    var1 = float(((r1.x_edges - (marg1 * r1.x_edges).sum() * dx) ** 2 * marg1).sum() * dx)
    var2 = float(((r2.x_edges - (marg2 * r2.x_edges).sum() * dx) ** 2 * marg2).sum() * dx)
    assert var2 > var1


def test_kde2d_rejects_mismatched_lengths() -> None:
    with pytest.raises(ValueError, match="same length"):
        kde2d(np.array([0.0, 1.0]), np.array([0.0]))


def test_kde2d_rejects_too_few_obs() -> None:
    with pytest.raises(ValueError, match="at least 2"):
        kde2d(np.array([1.0]), np.array([1.0]))


def test_kde2d_rejects_non_finite_input() -> None:
    with pytest.raises(ValueError, match="finite"):
        kde2d(np.array([0.0, np.nan, 1.0]), np.array([0.0, 1.0, 2.0]))


def test_kde2d_rejects_constant_series() -> None:
    with pytest.raises(ValueError, match=r"zero variance|constant"):
        kde2d(np.array([1.0, 1.0, 1.0, 1.0]), np.array([0.0, 1.0, 2.0, 3.0]))


def test_kde2d_rejects_bad_gridsize() -> None:
    x = np.array([0.0, 1.0, 2.0, 3.0])
    with pytest.raises(ValueError, match="gridsize"):
        kde2d(x, x, gridsize=3)


def test_kde2d_rejects_bad_bw_scale() -> None:
    x = np.array([0.0, 1.0, 2.0, 3.0])
    with pytest.raises(ValueError, match="bw_scale"):
        kde2d(x, x, bw_scale=0.0)
