import numpy as np
import pytest

from eos.analytics.estimators._cdcc_recursion import (
    cdcc_step,
    correlation_from_q,
    pd_floor,
)


def test_correlation_from_q_diagonalises_to_unit() -> None:
    q = np.array([[2.0, 0.6], [0.6, 0.5]])
    r = correlation_from_q(q)
    np.testing.assert_allclose(np.diag(r), [1.0, 1.0])
    assert r[0, 1] == pytest.approx(0.6)
    assert r[1, 0] == pytest.approx(0.6)


def test_cdcc_step_matches_hand_calc() -> None:
    q = np.array([[1.0, 0.2], [0.2, 1.0]])
    q_bar = np.array([[1.0, 0.3], [0.3, 1.0]])
    z = np.array([0.5, -0.5])
    alpha = 0.05
    beta = 0.9
    q_star = np.diag(np.sqrt(np.diag(q)))
    z_star = q_star @ z
    expected = (
        (1.0 - alpha - beta) * q_bar
        + alpha * np.outer(z_star, z_star)
        + beta * q
    )
    out = cdcc_step(q, z, q_bar=q_bar, alpha=alpha, beta=beta)
    np.testing.assert_allclose(out, expected)


def test_cdcc_step_reduces_to_q_when_alpha_beta_zero() -> None:
    q = np.array([[1.0, 0.4], [0.4, 1.0]])
    q_bar = np.array([[1.0, 0.1], [0.1, 1.0]])
    z = np.array([1.0, 1.0])
    out = cdcc_step(q, z, q_bar=q_bar, alpha=0.0, beta=0.0)
    np.testing.assert_allclose(out, q_bar)


def test_pd_floor_floors_negative_eigenvalues() -> None:
    a = np.array([[1.0, 1.0 - 1e-13], [1.0 - 1e-13, 1.0]])
    floored = pd_floor(a, eps=1e-8)
    eigs = np.linalg.eigvalsh(floored)
    assert eigs.min() >= 1e-9


def test_pd_floor_leaves_already_pd_unchanged() -> None:
    pd_mat = np.array([[2.0, 0.5], [0.5, 1.0]])
    floored = pd_floor(pd_mat, eps=1e-8)
    np.testing.assert_allclose(floored, pd_mat)
