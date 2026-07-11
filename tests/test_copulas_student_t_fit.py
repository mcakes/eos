import numpy as np
import pytest
from scipy.stats import chi2, multivariate_normal
from scipy.stats import t as student_t

from eos.analytics.copulas.student_t import (
    StudentTCopulaRecursionFit,
    fit_student_t_copula_recursion,
)


def _simulate_t_recursion_pits(
    *, omega: float, alpha: float, beta: float, df: float,
    rho_initial: float, n: int, seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    rho_tilde = 2.0 * np.arctanh(rho_initial)
    u = np.empty(n)
    v = np.empty(n)
    for t in range(n):
        rho_t = float(np.tanh(rho_tilde / 2.0))
        cov = np.array([[1.0, rho_t], [rho_t, 1.0]])
        z = multivariate_normal.rvs(mean=[0, 0], cov=cov, random_state=rng)
        w = chi2.rvs(df, random_state=rng) / df
        x = z / np.sqrt(w)
        u[t], v[t] = float(student_t.cdf(x[0], df)), float(
            student_t.cdf(x[1], df),
        )
        psi_t = float(
            student_t.ppf(u[t], df) * student_t.ppf(v[t], df),
        )
        rho_tilde = omega + beta * rho_tilde + alpha * psi_t
    return u, v


def test_fit_returns_student_t_copula_recursion_fit() -> None:
    u, v = _simulate_t_recursion_pits(
        omega=0.01, alpha=0.05, beta=0.95, df=8.0,
        rho_initial=0.3, n=2000, seed=0,
    )
    fit = fit_student_t_copula_recursion(u, v)
    assert isinstance(fit, StudentTCopulaRecursionFit)
    assert fit.n_obs == 2000
    assert fit.df >= 2.1


def test_fit_recovers_df_within_tolerance() -> None:
    df = 6.0
    u, v = _simulate_t_recursion_pits(
        omega=0.02, alpha=0.04, beta=0.94, df=df,
        rho_initial=0.2, n=5000, seed=3,
    )
    fit = fit_student_t_copula_recursion(u, v)
    # df is hard to estimate precisely from finite samples; loose tolerance.
    assert fit.df == pytest.approx(df, rel=0.4)


def test_fit_rejects_pits_out_of_range() -> None:
    with pytest.raises(ValueError, match="must lie in"):
        fit_student_t_copula_recursion(
            np.array([0.5, 0.0]), np.array([0.4, 0.6]),
        )
