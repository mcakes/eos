import numpy as np
import pytest

from eos.analytics.copulas._theta_recursion import (
    THETA_MAX,
    THETA_MIN,
    iterate_theta,
)


def test_iterate_theta_length_and_initial() -> None:
    psi = np.array([0.5, -0.3, 0.2])
    out = iterate_theta(
        psi_values=psi, omega=0.0, alpha=0.0, beta=0.0,
        theta_initial=1.5,
    )
    assert out.shape == (4,)
    assert out[0] == pytest.approx(1.5)


def test_iterate_theta_hand_computed_sequence() -> None:
    # With omega=0, beta=0, alpha=0 the recursion freezes at theta_initial.
    # With non-zero params, we hand-compute the trajectory.
    omega, alpha, beta = 0.1, 0.5, 0.5
    theta_initial = 2.0
    psi = np.array([0.4, -0.2])
    # theta_tilde_0 = log(theta_initial) = log(2)
    tilde0 = np.log(theta_initial)
    tilde1 = omega + beta * tilde0 + alpha * psi[0]
    tilde2 = omega + beta * tilde1 + alpha * psi[1]
    expected = np.array([
        theta_initial,
        np.exp(tilde1),
        np.exp(tilde2),
    ])
    out = iterate_theta(
        psi_values=psi, omega=omega, alpha=alpha, beta=beta,
        theta_initial=theta_initial,
    )
    np.testing.assert_allclose(out, expected, rtol=1e-12)


def test_iterate_theta_clips_to_bounds() -> None:
    # Drive theta past THETA_MAX with large positive psi values.
    huge_psi = np.array([100.0, 100.0, 100.0])
    out = iterate_theta(
        psi_values=huge_psi, omega=0.0, alpha=10.0, beta=0.0,
        theta_initial=1.0,
    )
    assert np.all(out <= THETA_MAX)
    assert np.all(out >= THETA_MIN)
    assert np.isfinite(out).all()


def test_iterate_theta_rejects_invalid_input() -> None:
    psi = np.array([[0.1, 0.2], [0.3, 0.4]])
    with pytest.raises(ValueError, match="1-D"):
        iterate_theta(psi_values=psi, omega=0.0, alpha=0.0, beta=0.0,
                      theta_initial=1.0)
    with pytest.raises(ValueError, match="positive"):
        iterate_theta(psi_values=np.array([0.0]), omega=0.0, alpha=0.0,
                      beta=0.0, theta_initial=0.0)
    with pytest.raises(ValueError, match="positive"):
        iterate_theta(psi_values=np.array([0.0]), omega=0.0, alpha=0.0,
                      beta=0.0, theta_initial=-1.0)
