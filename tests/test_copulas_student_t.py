from dataclasses import FrozenInstanceError

import numpy as np
import pytest
from scipy.stats import multivariate_t
from scipy.stats import t as student_t

from eos.analytics.copulas.base import BivariateCopula
from eos.analytics.copulas.student_t import StudentTCopula


def test_student_t_copula_is_frozen_dataclass() -> None:
    c = StudentTCopula(rho=0.3, df=5.0)
    with pytest.raises(FrozenInstanceError):
        c.rho = 0.4  # type: ignore[misc]


def _reference_logpdf_uv(u: float, v: float, rho: float, df: float) -> float:
    """Independent reference: log c(u,v) = log f_biv(z) - log f_uni(z_u) - log f_uni(z_v),
    with f_biv from scipy.stats.multivariate_t — different code path from the
    closed-form implementation."""
    zu = float(student_t.ppf(u, df))
    zv = float(student_t.ppf(v, df))
    shape = np.array([[1.0, rho], [rho, 1.0]])
    log_biv = float(multivariate_t.logpdf(
        np.array([zu, zv]), loc=[0.0, 0.0], shape=shape, df=df,
    ))
    log_uni_u = float(student_t.logpdf(zu, df))
    log_uni_v = float(student_t.logpdf(zv, df))
    return log_biv - log_uni_u - log_uni_v


def test_student_t_copula_satisfies_protocol() -> None:
    assert isinstance(StudentTCopula(rho=0.0, df=5.0), BivariateCopula)


@pytest.mark.parametrize("rho", [-0.6, 0.0, 0.4])
@pytest.mark.parametrize("df", [3.0, 8.0, 25.0])
def test_student_t_copula_logpdf_matches_reference(
    rho: float, df: float,
) -> None:
    c = StudentTCopula(rho=rho, df=df)
    for u, v in [(0.2, 0.4), (0.5, 0.5), (0.8, 0.7)]:
        expected = _reference_logpdf_uv(u, v, rho, df)
        assert c.logpdf_uv(u, v) == pytest.approx(expected, rel=1e-8, abs=1e-10)


def test_student_t_copula_samples_have_correct_correlation() -> None:
    rho = 0.5
    df = 8.0
    c = StudentTCopula(rho=rho, df=df)
    rng = np.random.default_rng(7)
    uv = c.sample(20_000, rng)
    assert uv.shape == (20_000, 2)
    assert ((uv > 0) & (uv < 1)).all()
    z = student_t.ppf(uv, df)
    empirical_rho = float(np.corrcoef(z[:, 0], z[:, 1])[0, 1])
    assert empirical_rho == pytest.approx(rho, abs=0.03)


@pytest.mark.parametrize(
    "rho,df,expected",
    [
        (0.5, 4.0, 2.0 * float(student_t.cdf(
            -np.sqrt((4.0 + 1.0) * (1.0 - 0.5) / (1.0 + 0.5)), 4.0 + 1.0,
        ))),
        (0.0, 6.0, 2.0 * float(student_t.cdf(
            -np.sqrt((6.0 + 1.0) * (1.0 - 0.0) / (1.0 + 0.0)), 6.0 + 1.0,
        ))),
        (0.8, 3.0, 2.0 * float(student_t.cdf(
            -np.sqrt((3.0 + 1.0) * (1.0 - 0.8) / (1.0 + 0.8)), 3.0 + 1.0,
        ))),
    ],
)
def test_student_t_lower_tail_dependence_matches_closed_form(
    rho: float, df: float, expected: float,
) -> None:
    c = StudentTCopula(rho=rho, df=df)
    assert c.lower_tail_dependence() == pytest.approx(expected, rel=1e-10)


def test_student_t_copula_rejects_df_below_minimum() -> None:
    with pytest.raises(ValueError, match="df"):
        StudentTCopula(rho=0.0, df=2.0)


def test_student_t_copula_rejects_rho_at_boundary() -> None:
    with pytest.raises(ValueError, match="rho"):
        StudentTCopula(rho=1.0, df=5.0)
