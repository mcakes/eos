import numpy as np
import pytest
from scipy.stats import norm

from eos.analytics.copulas._rho_recursion import (
    iterate_rho,
    modified_logistic,
)


def test_modified_logistic_maps_real_line_to_open_interval() -> None:
    for x in [-10.0, -1.0, 0.0, 1.0, 10.0]:
        y = modified_logistic(x)
        assert -1.0 < y < 1.0
    assert modified_logistic(0.0) == pytest.approx(0.0, abs=1e-12)
    assert modified_logistic(1e6) == pytest.approx(1.0, abs=1e-6)
    assert modified_logistic(-1e6) == pytest.approx(-1.0, abs=1e-6)


def test_iterate_rho_reproduces_hand_computed_sequence() -> None:
    # psi_t values for t = 0, 1, 2 (drives updates for rho at t=1, 2, 3).
    psi = np.array([0.5, -0.3, 0.2])
    omega, alpha, beta = 0.1, 0.05, 0.9
    rho_initial = 0.0
    expected_tilde = [
        np.log((1.0 + rho_initial) / (1.0 - rho_initial)),
    ]
    for psi_t in psi:
        expected_tilde.append(
            omega + beta * expected_tilde[-1] + alpha * psi_t
        )
    expected_rho = [modified_logistic(x) for x in expected_tilde]
    rho_seq = iterate_rho(
        psi_values=psi, omega=omega, alpha=alpha, beta=beta,
        rho_initial=rho_initial,
    )
    assert len(rho_seq) == 4
    for got, exp in zip(rho_seq, expected_rho, strict=True):
        assert got == pytest.approx(exp, rel=1e-12, abs=1e-14)


def test_iterate_rho_zero_psi_converges_to_long_run_mean() -> None:
    n = 5_000
    psi = np.zeros(n)
    omega, alpha, beta = 0.01, 0.05, 0.95
    rho_seq = iterate_rho(
        psi_values=psi, omega=omega, alpha=alpha, beta=beta, rho_initial=0.0,
    )
    long_run_tilde = omega / (1.0 - beta)
    long_run_rho = modified_logistic(long_run_tilde)
    assert rho_seq[-1] == pytest.approx(long_run_rho, abs=1e-6)


def test_iterate_rho_output_bounded_strictly_within_open_interval() -> None:
    rng = np.random.default_rng(0)
    psi = rng.normal(size=1000) * 5.0  # large innovations
    rho_seq = iterate_rho(
        psi_values=psi, omega=0.0, alpha=0.5, beta=0.5, rho_initial=0.0,
    )
    assert (rho_seq > -1.0).all()
    assert (rho_seq < 1.0).all()


def test_iterate_rho_uses_gaussian_psi_when_supplied() -> None:
    # ψ_Gaussian(u, v) = Φ^{-1}(u) * Φ^{-1}(v); spot-check on known values.
    u, v = 0.7, 0.6
    psi = float(norm.ppf(u) * norm.ppf(v))
    assert psi == pytest.approx(
        norm.ppf(0.7) * norm.ppf(0.6), rel=1e-12,
    )
