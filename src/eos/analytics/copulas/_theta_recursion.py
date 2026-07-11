"""Patton recursion on a positive parameter (e.g. Clayton theta).

    theta_tilde_t = omega + beta * theta_tilde_{t-1} + alpha * psi_{t-1}
    theta_t       = exp(theta_tilde_t)

The exp link keeps theta > 0. The trajectory is clipped to
[THETA_MIN, THETA_MAX] at each step as a numerical guard against
exp blow-up.
"""
from __future__ import annotations

import numpy as np

THETA_MIN = 1e-3
THETA_MAX = 1e3


def iterate_theta(
    *,
    psi_values: np.ndarray,
    omega: float,
    alpha: float,
    beta: float,
    theta_initial: float,
) -> np.ndarray:
    psi = np.asarray(psi_values, dtype=float)
    if psi.ndim != 1:
        raise ValueError(f"psi_values must be 1-D; got shape {psi.shape}")
    if theta_initial <= 0.0:
        raise ValueError(f"theta_initial must be positive; got {theta_initial}")
    theta_tilde = float(np.log(theta_initial))
    out = np.empty(len(psi) + 1, dtype=float)
    out[0] = float(np.clip(np.exp(theta_tilde), THETA_MIN, THETA_MAX))
    for t in range(len(psi)):
        theta_tilde = omega + beta * theta_tilde + alpha * float(psi[t])
        out[t + 1] = float(np.clip(np.exp(theta_tilde), THETA_MIN, THETA_MAX))
    return out
