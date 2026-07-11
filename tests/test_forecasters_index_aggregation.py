from __future__ import annotations

import numpy as np
import pytest

from eos.analytics.forecasters._index_aggregation import aggregate_to_index_cov


def test_matches_hand_calc_two_indices_three_constituents() -> None:
    sigma_n = np.array([
        [1.0, 0.5, 0.2],
        [0.5, 1.5, 0.3],
        [0.2, 0.3, 0.8],
    ])
    weights = np.array([
        [0.6, 0.0],
        [0.4, 0.0],
        [0.0, 1.0],
    ])
    expected = weights.T @ sigma_n @ weights
    out = aggregate_to_index_cov(sigma_n, weights)
    np.testing.assert_allclose(out, expected)


def test_psd_preserved() -> None:
    rng = np.random.default_rng(0)
    a = rng.standard_normal((10, 10))
    sigma_n = a @ a.T + np.eye(10)
    weights = rng.uniform(0.0, 1.0, (10, 3))
    weights = weights / weights.sum(axis=0, keepdims=True)
    out = aggregate_to_index_cov(sigma_n, weights)
    eigs = np.linalg.eigvalsh(out)
    assert (eigs > 0).all()


def test_shape_is_k_by_k() -> None:
    sigma_n = np.eye(7)
    weights = np.zeros((7, 3))
    weights[0, 0] = 1.0
    weights[1, 1] = 1.0
    weights[2, 2] = 1.0
    out = aggregate_to_index_cov(sigma_n, weights)
    assert out.shape == (3, 3)


def test_rejects_shape_mismatch() -> None:
    sigma_n = np.eye(5)
    weights = np.ones((6, 2))
    with pytest.raises(ValueError, match="shape"):
        aggregate_to_index_cov(sigma_n, weights)


def test_rejects_non_square_sigma_n() -> None:
    sigma_n = np.ones((5, 4))
    weights = np.ones((5, 2))
    with pytest.raises(ValueError, match="square"):
        aggregate_to_index_cov(sigma_n, weights)


def test_rejects_zero_weight_column() -> None:
    sigma_n = np.eye(3)
    weights = np.array([[1.0, 0.0], [0.0, 0.0], [0.0, 0.0]])
    with pytest.raises(ValueError, match="all-zero"):
        aggregate_to_index_cov(sigma_n, weights)


def test_rejects_non_finite_values() -> None:
    sigma_n = np.eye(3)
    sigma_n[0, 0] = np.nan
    weights = np.eye(3)[:, :2]
    with pytest.raises(ValueError, match="non-finite"):
        aggregate_to_index_cov(sigma_n, weights)
