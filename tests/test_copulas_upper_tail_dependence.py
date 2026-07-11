import numpy as np
import pytest
from scipy.stats import t as student_t_dist

from eos.analytics.copulas.gaussian import GaussianCopula
from eos.analytics.copulas.student_t import StudentTCopula


@pytest.mark.parametrize("rho", [-0.5, 0.0, 0.5, 0.9])
def test_gaussian_upper_tail_dependence_is_zero(rho: float) -> None:
    assert GaussianCopula(rho=rho).upper_tail_dependence() == 0.0


@pytest.mark.parametrize("rho", [0.0, 0.3, 0.7, 0.9])
@pytest.mark.parametrize("df", [2.5, 4.0, 10.0])
def test_student_t_upper_tail_dependence_matches_independent_oracle(
    rho: float, df: float,
) -> None:
    # Independent oracle: closed form computed inline via scipy CDF with
    # negated argument, exercising a different arithmetic path than the
    # production implementation (which uses scipy.stats.t.sf directly).
    arg = np.sqrt((df + 1.0) * (1.0 - rho) / (1.0 + rho))
    oracle = 2.0 * float(student_t_dist.cdf(-arg, df + 1.0))
    actual = StudentTCopula(rho=rho, df=df).upper_tail_dependence()
    assert actual == pytest.approx(oracle, abs=1e-10)


def test_student_t_upper_equals_lower_by_exchange_symmetry() -> None:
    c = StudentTCopula(rho=0.6, df=5.0)
    assert c.upper_tail_dependence() == pytest.approx(
        c.lower_tail_dependence(), abs=1e-12,
    )


def test_student_t_upper_td_increases_with_rho() -> None:
    df = 4.0
    tds = [StudentTCopula(rho=r, df=df).upper_tail_dependence()
           for r in [0.1, 0.3, 0.5, 0.7, 0.9]]
    assert all(tds[i] < tds[i + 1] for i in range(len(tds) - 1))


def test_student_t_upper_td_decreases_with_df() -> None:
    rho = 0.6
    tds = [StudentTCopula(rho=rho, df=d).upper_tail_dependence()
           for d in [2.5, 4.0, 8.0, 30.0]]
    assert all(tds[i] > tds[i + 1] for i in range(len(tds) - 1))
