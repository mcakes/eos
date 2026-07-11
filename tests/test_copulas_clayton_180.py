from dataclasses import FrozenInstanceError

import numpy as np
import pytest

from eos.analytics.copulas.clayton import ClaytonCopula
from eos.analytics.copulas.clayton_180 import (
    Clayton180Copula,
    fit_clayton_180_copula_recursion,
)


def test_clayton180_is_frozen_dataclass() -> None:
    c = Clayton180Copula(theta=2.0)
    with pytest.raises(FrozenInstanceError):
        c.theta = 3.0  # type: ignore[misc]


@pytest.mark.parametrize("u,v,theta", [
    (0.3, 0.4, 0.5),
    (0.7, 0.6, 2.0),
    (0.9, 0.8, 5.0),
])
def test_clayton180_logpdf_matches_rotated_clayton(
    u: float, v: float, theta: float,
) -> None:
    # Oracle: rotate via the 0° impl applied to (1-u, 1-v).
    expected = ClaytonCopula(theta=theta).logpdf_uv(1.0 - u, 1.0 - v)
    actual = Clayton180Copula(theta=theta).logpdf_uv(u, v)
    assert actual == pytest.approx(expected, abs=1e-12)


def test_clayton180_sample_is_one_minus_clayton_sample() -> None:
    # Seeding both samplers with the same Generator yields paired draws.
    theta = 1.5
    rng_a = np.random.default_rng(0)
    rng_b = np.random.default_rng(0)
    clayton_samples = ClaytonCopula(theta=theta).sample(500, rng_a)
    c180_samples = Clayton180Copula(theta=theta).sample(500, rng_b)
    np.testing.assert_allclose(c180_samples, 1.0 - clayton_samples, atol=1e-12)


def test_clayton180_lower_tail_dependence_is_zero() -> None:
    for theta in [0.5, 2.0, 10.0]:
        assert Clayton180Copula(theta=theta).lower_tail_dependence() == 0.0


@pytest.mark.parametrize("theta", [0.5, 1.0, 2.0, 5.0])
def test_clayton180_upper_tail_dependence(theta: float) -> None:
    expected = 2.0 ** (-1.0 / theta)
    assert Clayton180Copula(theta=theta).upper_tail_dependence() == pytest.approx(expected)


def test_clayton180_fit_uses_rotated_data() -> None:
    # Simulate from Clayton (lower-tail), invert to make it upper-tail, fit Clayton180.
    rng = np.random.default_rng(0)
    samples = ClaytonCopula(theta=2.0).sample(1500, rng)
    u = 1.0 - samples[:, 0]
    v = 1.0 - samples[:, 1]
    fit = fit_clayton_180_copula_recursion(u, v)
    # Trajectory should hover near theta_initial ~ 2.0 (data are stationary).
    assert fit.theta_trajectory.mean() == pytest.approx(2.0, abs=0.5)
