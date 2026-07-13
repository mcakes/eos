import numpy as np
import pytest
from scipy.stats import chi2, multivariate_normal
from scipy.stats import t as student_t

from eos.analytics.copulas.student_t import (
    StudentTCopula,
    StudentTCopulaRecursionFit,
    fit_student_t_copula_recursion,
)
from tests.conftest import (
    constant_copula_max_log_likelihood,
    likelihood_ratio,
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


_T_TRUTH = {"omega": 0.02, "alpha": 0.04, "beta": 0.94, "df": 6.0,
            "rho_initial": 0.2}


@pytest.fixture(scope="module")
def t_dynamic_pits() -> tuple[np.ndarray, np.ndarray]:
    return _simulate_t_recursion_pits(**_T_TRUTH, n=5000, seed=3)


@pytest.fixture(scope="module")
def t_dynamic_fit(
    t_dynamic_pits: tuple[np.ndarray, np.ndarray],
) -> StudentTCopulaRecursionFit:
    return fit_student_t_copula_recursion(*t_dynamic_pits)


def test_fit_recovers_recursion_params_and_df(
    t_dynamic_fit: StudentTCopulaRecursionFit,
) -> None:
    """This used to assert `df` alone, at rel=0.4 — so df anywhere in [3.6, 8.4]
    passed, and omega, alpha and beta were never checked at all. A fitter that
    ignored psi_t entirely was untested here.

    They are in fact recovered well: at this n the fit returns
    (0.020, 0.047, 0.937, df=6.37) against a truth of (0.02, 0.04, 0.94, 6.0).
    Tolerances below are ~3 sampling sds, and the alpha bound excludes the
    degenerate alpha = 0.
    """
    fit = t_dynamic_fit
    assert fit.omega == pytest.approx(_T_TRUTH["omega"], abs=0.02)
    assert fit.alpha == pytest.approx(_T_TRUTH["alpha"], abs=0.025)  # excludes 0
    assert fit.beta == pytest.approx(_T_TRUTH["beta"], abs=0.04)     # excludes 0
    assert fit.df == pytest.approx(_T_TRUTH["df"], rel=0.25)


def test_fit_beats_the_constant_rho_null(
    t_dynamic_pits: tuple[np.ndarray, np.ndarray],
    t_dynamic_fit: StudentTCopulaRecursionFit,
) -> None:
    """The recursion nests a constant-(rho, df) Student-t copula at alpha = 0.
    Beating it by more than two parameters' worth of likelihood is what says the
    dynamics are real. Measured 102-166 across seeds — by far the sharpest
    separation of the three families, since the t copula's tail behaviour makes
    time variation in rho very visible."""
    null = constant_copula_max_log_likelihood(
        *t_dynamic_pits,
        lambda rho, df: StudentTCopula(rho=float(rho), df=float(df)),
        [0.3, 8.0], [(-0.98, 0.98), (2.2, 60.0)],
    )
    assert likelihood_ratio(t_dynamic_fit.log_likelihood, null) > 15.0


def test_fit_rejects_pits_out_of_range() -> None:
    with pytest.raises(ValueError, match="must lie in"):
        fit_student_t_copula_recursion(
            np.array([0.5, 0.0]), np.array([0.4, 0.6]),
        )
