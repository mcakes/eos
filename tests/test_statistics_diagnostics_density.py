import numpy as np
import pytest

from eos.analytics.copulas.gaussian import GaussianCopula
from eos.analytics.copulas.student_t import StudentTCopula
from eos.analytics.evaluation.diagnostics_density import (
    _DEFAULT_QUANTILES,
    empirical_tail_dependence,
    model_tail_dependence,
)


def test_empirical_td_columns_and_length() -> None:
    rng = np.random.default_rng(0)
    x = rng.standard_normal(2000)
    y = rng.standard_normal(2000)
    df = empirical_tail_dependence(x, y)
    assert list(df.columns) == ["q", "lambda_lower", "lambda_upper"]
    assert len(df) == len(_DEFAULT_QUANTILES)


def test_empirical_td_independent_baseline() -> None:
    rng = np.random.default_rng(1)
    x = rng.standard_normal(5000)
    y = rng.standard_normal(5000)
    df = empirical_tail_dependence(x, y)
    for _, row in df.iterrows():
        assert row["lambda_lower"] == pytest.approx(row["q"], abs=0.05)
        assert row["lambda_upper"] == pytest.approx(row["q"], abs=0.05)


def test_empirical_td_t_copula_shows_excess_lower_tail() -> None:
    rng = np.random.default_rng(2)
    c = StudentTCopula(rho=0.8, df=4.0)
    uv = c.sample(5000, rng)
    from scipy.stats import norm
    x = norm.ppf(uv[:, 0])
    y = norm.ppf(uv[:, 1])
    df = empirical_tail_dependence(x, y)
    row = df.iloc[0]
    assert row["q"] == 0.01
    assert row["lambda_lower"] > 0.20
    assert row["lambda_upper"] > 0.20  # t-copula is symmetric


def test_empirical_td_rejects_mismatched_lengths() -> None:
    with pytest.raises(ValueError, match="same length"):
        empirical_tail_dependence(np.array([0.0, 1.0]), np.array([0.0]))


def test_empirical_td_rejects_quantiles_outside_range() -> None:
    x = np.random.default_rng(3).standard_normal(500)
    y = np.random.default_rng(4).standard_normal(500)
    with pytest.raises(ValueError, match="quantiles"):
        empirical_tail_dependence(x, y, quantiles=np.array([0.0, 0.5]))
    with pytest.raises(ValueError, match="quantiles"):
        empirical_tail_dependence(x, y, quantiles=np.array([0.1, 0.6]))


def test_empirical_td_rejects_non_increasing_quantiles() -> None:
    x = np.random.default_rng(5).standard_normal(500)
    y = np.random.default_rng(6).standard_normal(500)
    with pytest.raises(ValueError, match="increasing"):
        empirical_tail_dependence(x, y, quantiles=np.array([0.1, 0.05]))


def test_empirical_td_rejects_too_few_obs_for_smallest_q() -> None:
    x = np.array([0.0, 1.0, 2.0])
    y = np.array([0.0, 1.0, 2.0])
    with pytest.raises(ValueError, match="observations"):
        empirical_tail_dependence(x, y, quantiles=np.array([0.01]))


def test_model_td_gaussian_is_zero() -> None:
    df = model_tail_dependence(GaussianCopula(rho=0.8))
    assert (df["lambda_lower"] == 0.0).all()
    assert (df["lambda_upper"] == 0.0).all()
    assert list(df.columns) == ["q", "lambda_lower", "lambda_upper"]


def test_model_td_student_t_matches_copula_methods() -> None:
    c = StudentTCopula(rho=0.8, df=4.0)
    df = model_tail_dependence(c)
    assert df["lambda_lower"].values == pytest.approx(
        np.full(len(df), c.lower_tail_dependence())
    )
    assert df["lambda_upper"].values == pytest.approx(
        np.full(len(df), c.upper_tail_dependence())
    )
