import numpy as np
import pytest

from eos.analytics.forecasters._heavy_recursion import (
    covariance_target,
    heavy_step,
    iterate_heavy_state,
)


def test_heavy_step_matches_hand_calc() -> None:
    state = np.array([[1.0, 0.2], [0.2, 1.0]])
    rc_prev = np.array([[2.0, 0.5], [0.5, 1.5]])
    target = np.array([[1.5, 0.3], [0.3, 1.2]])
    alpha, beta = 0.1, 0.8
    out = heavy_step(state, rc_prev, target=target, alpha=alpha, beta=beta)
    expected = (1 - alpha - beta) * target + alpha * rc_prev + beta * state
    np.testing.assert_allclose(out, expected)


def test_heavy_step_collapses_to_target_when_alpha_beta_zero() -> None:
    state = np.array([[2.0, 0.0], [0.0, 1.5]])
    rc_prev = np.array([[3.0, 0.1], [0.1, 2.5]])
    target = np.array([[1.0, 0.5], [0.5, 1.0]])
    out = heavy_step(state, rc_prev, target=target, alpha=0.0, beta=0.0)
    np.testing.assert_allclose(out, target)


def test_heavy_step_is_psd_for_psd_inputs_and_nonneg_weights() -> None:
    rng = np.random.default_rng(0)
    a = rng.standard_normal((3, 3))
    state = a @ a.T + np.eye(3)
    b = rng.standard_normal((3, 3))
    rc_prev = b @ b.T + np.eye(3)
    c = rng.standard_normal((3, 3))
    target = c @ c.T + np.eye(3)
    out = heavy_step(state, rc_prev, target=target, alpha=0.05, beta=0.9)
    eigs = np.linalg.eigvalsh(out)
    assert (eigs > 0).all()


def test_covariance_target_is_arithmetic_mean() -> None:
    rc = np.stack([
        np.array([[1.0, 0.2], [0.2, 1.0]]),
        np.array([[2.0, 0.4], [0.4, 1.5]]),
        np.array([[1.5, 0.3], [0.3, 1.2]]),
    ])
    expected = rc.mean(axis=0)
    out = covariance_target(rc)
    np.testing.assert_allclose(out, expected)


def test_iterate_heavy_state_matches_step_by_step_unrolling() -> None:
    """iterate_heavy_state(rc_history, ...) should produce the same trajectory
    as manually unrolling heavy_step over rc_history."""
    rng = np.random.default_rng(0)
    n = 10
    p = 2
    rc_hist = np.stack([np.eye(p) + 0.01 * (i + 1) * rng.standard_normal((p, p))
                        @ rng.standard_normal((p, p)).T for i in range(n)])
    target = covariance_target(rc_hist)
    initial = target
    alpha, beta = 0.1, 0.8

    # Reference: unroll manually
    states = [initial]
    state = initial
    for t in range(n):
        state = heavy_step(
            state, rc_hist[t], target=target, alpha=alpha, beta=beta,
        )
        states.append(state)
    expected = np.stack(states)  # shape (n+1, p, p)

    out = iterate_heavy_state(
        rc_hist, target=target, alpha=alpha, beta=beta, initial=initial,
    )
    np.testing.assert_allclose(out, expected)
    assert out.shape == (n + 1, p, p)


def test_iterate_heavy_state_uses_target_as_default_initial() -> None:
    rc_hist = np.stack([np.eye(2), 1.5 * np.eye(2), np.eye(2)])
    target = covariance_target(rc_hist)
    out = iterate_heavy_state(
        rc_hist, target=target, alpha=0.05, beta=0.9,
    )
    np.testing.assert_allclose(out[0], target)


def test_iterate_heavy_state_rejects_negative_weights() -> None:
    rc_hist = np.stack([np.eye(2), np.eye(2)])
    target = np.eye(2)
    with pytest.raises(ValueError, match="non-negative"):
        iterate_heavy_state(
            rc_hist, target=target, alpha=-0.01, beta=0.5,
        )
