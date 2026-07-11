from dataclasses import FrozenInstanceError

import numpy as np
import pytest
from scipy.stats import multivariate_normal, norm

from eos.analytics.copulas.base import BivariateCopula
from eos.analytics.copulas.gaussian import GaussianCopula


def test_gaussian_copula_is_frozen_dataclass() -> None:
    c = GaussianCopula(rho=0.3)
    assert c.rho == 0.3
    with pytest.raises(FrozenInstanceError):
        c.rho = 0.4  # type: ignore[misc]


def test_gaussian_copula_satisfies_protocol() -> None:
    assert isinstance(GaussianCopula(rho=0.0), BivariateCopula)


@pytest.mark.parametrize("rho", [-0.9, -0.3, 0.0, 0.3, 0.9])
def test_gaussian_copula_logpdf_matches_reference(rho: float) -> None:
    c = GaussianCopula(rho=rho)
    cov = np.array([[1.0, rho], [rho, 1.0]])
    for u, v in [(0.2, 0.4), (0.5, 0.5), (0.8, 0.7), (0.1, 0.9)]:
        z = np.array([norm.ppf(u), norm.ppf(v)])
        expected = (
            multivariate_normal.logpdf(z, mean=[0, 0], cov=cov)
            - norm.logpdf(z[0]) - norm.logpdf(z[1])
        )
        assert c.logpdf_uv(u, v) == pytest.approx(expected, rel=1e-9, abs=1e-12)


def test_gaussian_copula_logpdf_zero_correlation_is_zero() -> None:
    c = GaussianCopula(rho=0.0)
    assert c.logpdf_uv(0.4, 0.7) == pytest.approx(0.0, abs=1e-12)


def test_gaussian_copula_samples_have_correct_correlation() -> None:
    rho = 0.5
    c = GaussianCopula(rho=rho)
    rng = np.random.default_rng(42)
    uv = c.sample(20_000, rng)
    assert uv.shape == (20_000, 2)
    assert ((uv > 0) & (uv < 1)).all()
    z = norm.ppf(uv)
    empirical_rho = float(np.corrcoef(z[:, 0], z[:, 1])[0, 1])
    assert empirical_rho == pytest.approx(rho, abs=0.02)


def test_gaussian_copula_lower_tail_dependence_is_zero() -> None:
    for rho in [-0.5, 0.0, 0.5, 0.9]:
        assert GaussianCopula(rho=rho).lower_tail_dependence() == 0.0


def test_gaussian_copula_rejects_rho_at_boundary() -> None:
    with pytest.raises(ValueError, match="rho"):
        GaussianCopula(rho=1.0)
    with pytest.raises(ValueError, match="rho"):
        GaussianCopula(rho=-1.0)
