"""Pure-math helpers for the cDCC recursion (Aielli 2013)."""
from __future__ import annotations

import numpy as np


def correlation_from_q(q: np.ndarray) -> np.ndarray:
    """Convert a Q matrix to a correlation matrix via diagonal scaling.

    R = diag(1/sqrt(diag(Q))) @ Q @ diag(1/sqrt(diag(Q)))
    """
    inv_sqrt_diag = 1.0 / np.sqrt(np.diag(q))
    r = (q * inv_sqrt_diag).T * inv_sqrt_diag
    np.fill_diagonal(r, 1.0)
    return r


def cdcc_step(
    q: np.ndarray,
    z: np.ndarray,
    *,
    q_bar: np.ndarray,
    alpha: float,
    beta: float,
) -> np.ndarray:
    """One cDCC update step.

    Q_{t+1} = (1 - alpha - beta) * Q_bar + alpha * z*z*' + beta * Q_t
    where z*_t = diag(sqrt(diag(Q_t))) @ z_t  (Aielli's correction).
    """
    q_star = np.diag(np.sqrt(np.diag(q)))
    z_star = q_star @ z
    return (
        (1.0 - alpha - beta) * q_bar
        + alpha * np.outer(z_star, z_star)
        + beta * q
    )


def pd_floor(matrix: np.ndarray, *, eps: float = 1e-10) -> np.ndarray:
    """Project a symmetric matrix to PD by flooring eigenvalues at `eps`.

    Returns the original matrix unchanged if it is already strictly PD.
    """
    eigs = np.linalg.eigvalsh(matrix)
    if eigs.min() > eps:
        return matrix
    eigvals, eigvecs = np.linalg.eigh(matrix)
    eigvals_clipped = np.maximum(eigvals, eps)
    return np.asarray((eigvecs * eigvals_clipped) @ eigvecs.T)
