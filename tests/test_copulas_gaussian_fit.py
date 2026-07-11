import numpy as np
import pytest
from scipy.stats import norm

from eos.analytics.copulas._rho_recursion import iterate_rho
from eos.analytics.copulas.gaussian import (
    GaussianCopulaRecursionFit,
    fit_gaussian_copula_recursion,
)


def _simulate_recursion_pits(
    *, omega: float, alpha: float, beta: float, rho_initial: float,
    n: int, seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Simulate (u_t, v_t) under a known Gaussian-copula recursion."""
    rng = np.random.default_rng(seed)
    rho_tilde = 2.0 * np.arctanh(rho_initial)
    u = np.empty(n)
    v = np.empty(n)
    for t in range(n):
        rho_t = float(np.tanh(rho_tilde / 2.0))
        cov = np.array([[1.0, rho_t], [rho_t, 1.0]])
        z = rng.multivariate_normal(mean=[0.0, 0.0], cov=cov)
        u[t], v[t] = norm.cdf(z[0]), norm.cdf(z[1])
        psi_t = float(norm.ppf(u[t]) * norm.ppf(v[t]))
        rho_tilde = omega + beta * rho_tilde + alpha * psi_t
    return u, v


def test_fit_returns_gaussian_copula_recursion_fit() -> None:
    u, v = _simulate_recursion_pits(
        omega=0.01, alpha=0.05, beta=0.95, rho_initial=0.3, n=2000, seed=0,
    )
    fit = fit_gaussian_copula_recursion(u, v)
    assert isinstance(fit, GaussianCopulaRecursionFit)
    assert fit.n_obs == 2000


def test_fit_recovers_recursion_params_within_tolerance() -> None:
    omega, alpha, beta = 0.02, 0.06, 0.92
    rho_initial = 0.2
    u, v = _simulate_recursion_pits(
        omega=omega, alpha=alpha, beta=beta, rho_initial=rho_initial,
        n=5000, seed=1,
    )
    fit = fit_gaussian_copula_recursion(u, v)
    assert fit.omega == pytest.approx(omega, abs=0.05)
    assert fit.alpha == pytest.approx(alpha, abs=0.05)
    assert fit.beta == pytest.approx(beta, abs=0.05)


def test_fit_rho_trajectory_consistent_with_recursion() -> None:
    u, v = _simulate_recursion_pits(
        omega=0.01, alpha=0.05, beta=0.95, rho_initial=0.3, n=500, seed=2,
    )
    fit = fit_gaussian_copula_recursion(u, v)
    psi = norm.ppf(np.clip(u, 1e-8, 1.0 - 1e-8)) * norm.ppf(
        np.clip(v, 1e-8, 1.0 - 1e-8),
    )
    expected = iterate_rho(
        psi_values=psi[:-1],
        omega=fit.omega, alpha=fit.alpha, beta=fit.beta,
        rho_initial=fit.rho_initial,
    )
    np.testing.assert_allclose(fit.rho_trajectory, expected, atol=1e-12)


def test_fit_rejects_mismatched_input_lengths() -> None:
    with pytest.raises(ValueError, match="length"):
        fit_gaussian_copula_recursion(np.array([0.3, 0.5]), np.array([0.6]))


def test_fit_rejects_pits_out_of_range() -> None:
    with pytest.raises(ValueError, match="must lie in"):
        fit_gaussian_copula_recursion(np.array([0.5, 1.5]), np.array([0.4, 0.6]))
