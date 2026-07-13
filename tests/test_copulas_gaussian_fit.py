import numpy as np
import pytest
from scipy.stats import norm

from eos.analytics.copulas._rho_recursion import iterate_rho
from eos.analytics.copulas.gaussian import (
    GaussianCopula,
    GaussianCopulaRecursionFit,
    fit_gaussian_copula_recursion,
)
from tests.conftest import (
    constant_copula_max_log_likelihood,
    likelihood_ratio,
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


# The n=5000 simulation drives `sample()` one step at a time and the fit is not
# cheap, so both are done once per module rather than once per test — several
# tests below interrogate the *same* fitted model from different angles.
_TRUTH = {"omega": 0.02, "alpha": 0.06, "beta": 0.92, "rho_initial": 0.2}


@pytest.fixture(scope="module")
def dynamic_pits() -> tuple[np.ndarray, np.ndarray]:
    return _simulate_recursion_pits(**_TRUTH, n=5000, seed=1)


@pytest.fixture(scope="module")
def dynamic_fit(
    dynamic_pits: tuple[np.ndarray, np.ndarray],
) -> GaussianCopulaRecursionFit:
    return fit_gaussian_copula_recursion(*dynamic_pits)


def _constant_rho_null(u: np.ndarray, v: np.ndarray) -> float:
    return constant_copula_max_log_likelihood(
        u, v, lambda rho: GaussianCopula(rho=float(rho)), [0.3], [(-0.98, 0.98)],
    )


def test_fit_returns_gaussian_copula_recursion_fit() -> None:
    u, v = _simulate_recursion_pits(
        omega=0.01, alpha=0.05, beta=0.95, rho_initial=0.3, n=2000, seed=0,
    )
    fit = fit_gaussian_copula_recursion(u, v)
    assert isinstance(fit, GaussianCopulaRecursionFit)
    assert fit.n_obs == 2000


def test_fit_recovers_recursion_params_within_tolerance(
    dynamic_fit: GaussianCopulaRecursionFit,
) -> None:
    """Tolerances are ~3 sampling standard deviations, measured over 12 seeds at
    this n: sd(omega)=0.012, sd(alpha)=0.010, sd(beta)=0.029.

    The alpha and beta bounds are tight enough to *exclude the degenerate fit* —
    a fitter that ignored psi_t and returned alpha = 0 fails, since 0.06 > 0.03.
    That was not true of the old bounds (all abs=0.05).

    omega is deliberately looser, and no honest single-sample tolerance can fix
    that: when beta -> 1, omega and the long-run level are near-collinear, so
    omega's sampling sd (0.012) is comparable to omega itself (0.02) and a bound
    that excluded omega = 0 would be asserting more than the data supports. The
    guard against a lazy fitter is the likelihood-ratio test below, not this.
    """
    fit = dynamic_fit
    assert fit.omega == pytest.approx(_TRUTH["omega"], abs=0.04)
    assert fit.alpha == pytest.approx(_TRUTH["alpha"], abs=0.03)  # excludes 0
    assert fit.beta == pytest.approx(_TRUTH["beta"], abs=0.09)    # excludes 0


def test_fit_beats_the_constant_rho_null_on_time_varying_data(
    dynamic_pits: tuple[np.ndarray, np.ndarray],
    dynamic_fit: GaussianCopulaRecursionFit,
) -> None:
    """The test a fitter that ignored psi_t cannot pass.

    Parameter tolerances can always be argued down; this cannot. The recursion
    nests a constant-rho Gaussian copula at alpha = 0, so if the fit has learned
    real dynamics it must beat that null by more than two parameters' worth of
    likelihood. Measured across seeds the statistic runs 27-64 here.
    """
    null = _constant_rho_null(*dynamic_pits)
    assert likelihood_ratio(dynamic_fit.log_likelihood, null) > 15.0


def test_fit_finds_no_dynamics_when_there_are_none() -> None:
    """The size half of the pair above. On constant-rho data the recursion must
    *not* manufacture dynamics — the likelihood ratio should sit in its chi2_2
    null range (measured 0.0-0.8 across seeds), nowhere near the threshold the
    power test clears.

    Without this, `test_fit_beats_the_constant_rho_null...` could be passed by a
    fitter that simply overfits noise."""
    rng = np.random.default_rng(11)
    u, v = _simulate_recursion_pits(
        omega=float(np.arctanh(0.5)), alpha=0.0, beta=0.0,
        rho_initial=0.5, n=5000, seed=int(rng.integers(1000)),
    )
    fit = fit_gaussian_copula_recursion(u, v)
    assert likelihood_ratio(fit.log_likelihood, _constant_rho_null(u, v)) < 10.0


def test_fitted_trajectory_tracks_the_true_one(
    dynamic_pits: tuple[np.ndarray, np.ndarray],
    dynamic_fit: GaussianCopulaRecursionFit,
) -> None:
    """What the model is actually *for*. omega may be weakly identified, but the
    rho_t path is not — and the path is what a forecaster consumes. Measured
    correlation with the true path runs 0.94-0.9999 across seeds."""
    u, v = dynamic_pits
    truth = iterate_rho(
        psi_values=norm.ppf(u) * norm.ppf(v), **_TRUTH,
    )
    n = len(u)
    assert np.corrcoef(dynamic_fit.rho_trajectory[:n], truth[:n])[0, 1] > 0.9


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
