"""Pure-math helpers for the scalar HEAVY-RR recursion (Noureldin-Shephard-
Sheppard 2012).

Two recursions of identical shape — H equation (drives daily-return cov) and
M equation (drives realized-measure expectation) — are both applied via
`heavy_step`. The trajectory helper `iterate_heavy_state` consumes a series
of RC matrices and emits the full state trajectory; used both during QMLE
optimization (to compute log-likelihood across all t) and during fit
finalisation (to extract the training-end H_last / M_last).
"""
from __future__ import annotations

import numpy as np


def heavy_step(
    state: np.ndarray,
    rc_prev: np.ndarray,
    *,
    target: np.ndarray,
    alpha: float,
    beta: float,
) -> np.ndarray:
    """One scalar HEAVY-RR update step:

        state_{t+1} = (1 - alpha - beta) * target + alpha * rc_prev + beta * state_t
    """
    return (1.0 - alpha - beta) * target + alpha * rc_prev + beta * state


def covariance_target(rc_history: np.ndarray) -> np.ndarray:
    """Sample mean over axis 0. Used as both H_bar and M_bar in the canonical
    scalar HEAVY-RR specification (covariance targeting)."""
    return np.asarray(rc_history.mean(axis=0))


def iterate_heavy_state(
    rc_history: np.ndarray,
    *,
    target: np.ndarray,
    alpha: float,
    beta: float,
    initial: np.ndarray | None = None,
) -> np.ndarray:
    """Roll the recursion forward through `rc_history`. Returns a (T+1, p, p)
    trajectory where index 0 is `initial` (defaults to `target`) and index t
    is the state after consuming `rc_history[0:t]`."""
    if alpha < 0 or beta < 0:
        raise ValueError("alpha and beta must be non-negative")
    n_obs = rc_history.shape[0]
    p = rc_history.shape[1]
    trajectory = np.empty((n_obs + 1, p, p))
    trajectory[0] = target if initial is None else initial
    for t in range(n_obs):
        trajectory[t + 1] = heavy_step(
            trajectory[t], rc_history[t], target=target,
            alpha=alpha, beta=beta,
        )
    return trajectory
