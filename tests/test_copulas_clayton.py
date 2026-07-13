import math
from dataclasses import FrozenInstanceError

import numpy as np
import pytest
from scipy.stats import kendalltau, kstest

from eos.analytics.copulas.clayton import (
    THETA_MIN,
    ClaytonCopula,
    ClaytonCopulaRecursionFit,
    fit_clayton_copula_recursion,
)
from tests.conftest import (
    constant_copula_max_log_likelihood,
    likelihood_ratio,
)


def test_clayton_is_frozen_dataclass() -> None:
    c = ClaytonCopula(theta=2.0)
    with pytest.raises(FrozenInstanceError):
        c.theta = 3.0  # type: ignore[misc]


def test_clayton_rejects_theta_at_or_below_zero() -> None:
    with pytest.raises(ValueError, match="theta"):
        ClaytonCopula(theta=0.0)
    with pytest.raises(ValueError, match="theta"):
        ClaytonCopula(theta=-0.5)


def test_clayton_accepts_small_positive_theta() -> None:
    c = ClaytonCopula(theta=THETA_MIN)
    assert c.theta == THETA_MIN


def _reference_logpdf(u: float, v: float, theta: float) -> float:
    """Independent oracle via math.log / math.pow."""
    term1 = math.log(1.0 + theta)
    term2 = (-theta - 1.0) * (math.log(u) + math.log(v))
    inner = math.pow(u, -theta) + math.pow(v, -theta) - 1.0
    term3 = (-1.0 / theta - 2.0) * math.log(inner)
    return term1 + term2 + term3


@pytest.mark.parametrize("u,v,theta", [
    (0.3, 0.4, 0.5),
    (0.7, 0.6, 2.0),
    (0.9, 0.8, 5.0),
    (0.1, 0.2, 1.0),
])
def test_clayton_logpdf_matches_independent_oracle(
    u: float, v: float, theta: float,
) -> None:
    expected = _reference_logpdf(u, v, theta)
    actual = ClaytonCopula(theta=theta).logpdf_uv(u, v)
    assert actual == pytest.approx(expected, rel=1e-10)


def test_clayton_logpdf_is_symmetric() -> None:
    c = ClaytonCopula(theta=2.0)
    for u, v in [(0.2, 0.7), (0.5, 0.5), (0.9, 0.1)]:
        assert c.logpdf_uv(u, v) == pytest.approx(c.logpdf_uv(v, u), abs=1e-12)


def test_clayton_sample_returns_correct_shape() -> None:
    rng = np.random.default_rng(0)
    samples = ClaytonCopula(theta=1.5).sample(1000, rng)
    assert samples.shape == (1000, 2)
    assert np.all((samples > 0.0) & (samples < 1.0))


def test_clayton_sample_marginals_are_uniform() -> None:
    rng = np.random.default_rng(1)
    samples = ClaytonCopula(theta=2.0).sample(20000, rng)
    # KS test against uniform
    for col in (0, 1):
        _stat, p = kstest(samples[:, col], "uniform")
        assert p > 0.01, f"col {col}: KS p={p}"


@pytest.mark.parametrize("theta", [0.5, 2.0, 5.0])
def test_clayton_sample_matches_theoretical_kendalls_tau(theta: float) -> None:
    rng = np.random.default_rng(2)
    samples = ClaytonCopula(theta=theta).sample(10000, rng)
    tau, _ = kendalltau(samples[:, 0], samples[:, 1])
    expected_tau = theta / (theta + 2.0)
    assert tau == pytest.approx(expected_tau, abs=0.02)


@pytest.mark.parametrize("theta", [0.5, 1.0, 2.0, 5.0])
def test_clayton_lower_tail_dependence(theta: float) -> None:
    expected = 2.0 ** (-1.0 / theta)
    assert ClaytonCopula(theta=theta).lower_tail_dependence() == pytest.approx(expected)


def test_clayton_lower_tail_dependence_monotone_in_theta() -> None:
    thetas = [0.5, 1.0, 2.0, 5.0, 10.0]
    tds = [ClaytonCopula(theta=t).lower_tail_dependence() for t in thetas]
    assert all(tds[i] < tds[i + 1] for i in range(len(tds) - 1))


def test_clayton_upper_tail_dependence_is_zero() -> None:
    for theta in [0.5, 2.0, 10.0]:
        assert ClaytonCopula(theta=theta).upper_tail_dependence() == 0.0


def _simulate_clayton_recursion_pits(
    *, omega: float, alpha: float, beta: float, theta_initial: float,
    n: int, seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Independent oracle: simulate (u, v) under a known theta_t recursion
    using the production ClaytonCopula.sample one step at a time."""
    rng = np.random.default_rng(seed)
    theta_tilde = float(np.log(theta_initial))
    u = np.empty(n)
    v = np.empty(n)
    from scipy.stats import norm
    for t in range(n):
        theta_t = float(np.clip(np.exp(theta_tilde), THETA_MIN, 1e3))
        sample = ClaytonCopula(theta=theta_t).sample(1, rng)
        u[t], v[t] = float(sample[0, 0]), float(sample[0, 1])
        psi_t = float(norm.ppf(u[t]) * norm.ppf(v[t]))
        theta_tilde = omega + beta * theta_tilde + alpha * psi_t
    return u, v


def test_clayton_fit_returns_recursion_fit() -> None:
    u, v = _simulate_clayton_recursion_pits(
        omega=0.05, alpha=0.03, beta=0.95, theta_initial=2.0, n=1000, seed=0,
    )
    fit = fit_clayton_copula_recursion(u, v)
    assert isinstance(fit, ClaytonCopulaRecursionFit)
    assert fit.n_obs == 1000
    assert fit.theta_trajectory.shape == (1001,)


# Simulation and fit are shared: both tests below interrogate the same model.
_C_TRUTH = {"omega": 0.05, "alpha": 0.03, "beta": 0.95, "theta_initial": 2.0}


@pytest.fixture(scope="module")
def clayton_dynamic_pits() -> tuple[np.ndarray, np.ndarray]:
    return _simulate_clayton_recursion_pits(**_C_TRUTH, n=3000, seed=1)


@pytest.fixture(scope="module")
def clayton_dynamic_fit(
    clayton_dynamic_pits: tuple[np.ndarray, np.ndarray],
) -> ClaytonCopulaRecursionFit:
    return fit_clayton_copula_recursion(*clayton_dynamic_pits)


def _constant_theta_null(u: np.ndarray, v: np.ndarray) -> float:
    return constant_copula_max_log_likelihood(
        u, v, lambda theta: ClaytonCopula(theta=float(theta)),
        [2.0], [(0.05, 20.0)],
    )


def test_clayton_fit_recovers_params_within_tolerance(
    clayton_dynamic_fit: ClaytonCopulaRecursionFit,
) -> None:
    """Tolerances are ~3 sampling standard deviations, measured over 12 seeds at
    this n: sd(omega)=0.022, sd(alpha)=0.007, sd(beta)=0.018.

    The old bounds were all abs=0.1 — for alpha that is *fourteen* sampling sds,
    and more than three times alpha itself, so a fitter that ignored psi_t and
    returned alpha = 0 passed. It no longer does: 0.03 > 0.022.

    omega stays loose on purpose. With beta -> 1 it is near-collinear with the
    long-run level, so its sd (0.022) is comparable to omega itself (0.05) and no
    single-sample bound can honestly exclude omega = 0. The real guard is the
    likelihood-ratio test below.
    """
    fit = clayton_dynamic_fit
    assert fit.omega == pytest.approx(_C_TRUTH["omega"], abs=0.07)
    assert fit.alpha == pytest.approx(_C_TRUTH["alpha"], abs=0.022)  # excludes 0
    assert fit.beta == pytest.approx(_C_TRUTH["beta"], abs=0.055)    # excludes 0


def test_clayton_fit_beats_the_constant_theta_null(
    clayton_dynamic_pits: tuple[np.ndarray, np.ndarray],
    clayton_dynamic_fit: ClaytonCopulaRecursionFit,
) -> None:
    """The discriminator a loose tolerance cannot be: the recursion nests a
    constant-theta Clayton at alpha = 0, so a fit that has learned real dynamics
    must beat that null by more than two parameters' worth of likelihood.
    Measured 24-52 on time-varying data; ~0 on constant-theta data."""
    null = _constant_theta_null(*clayton_dynamic_pits)
    assert likelihood_ratio(clayton_dynamic_fit.log_likelihood, null) > 15.0


def test_clayton_fit_finds_no_dynamics_in_constant_theta_data() -> None:
    """Size half of the pair: draws from a *static* Clayton must not produce a
    likelihood ratio anywhere near the threshold above, or the power test would
    merely be detecting overfitting."""
    samples = ClaytonCopula(theta=2.0).sample(3000, np.random.default_rng(200))
    u, v = samples[:, 0], samples[:, 1]
    fit = fit_clayton_copula_recursion(u, v)
    assert likelihood_ratio(fit.log_likelihood, _constant_theta_null(u, v)) < 10.0
