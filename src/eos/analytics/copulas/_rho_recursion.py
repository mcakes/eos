"""Patton modified-logistic recursion on the copula correlation parameter.

The recursion is generic in the innovation function `psi`. Concrete copulas
supply their own `psi(u, v)` (e.g. Gaussian uses `Phi^{-1}(u) * Phi^{-1}(v)`,
Student-t uses `t_nu^{-1}(u) * t_nu^{-1}(v)`); the recursion itself is
copula-agnostic.

    rho_tilde_t = omega + beta * rho_tilde_{t-1} + alpha * psi_{t-1}
    rho_t       = Lambda(rho_tilde_t)
    Lambda(x)   = (1 - exp(-x)) / (1 + exp(-x))
"""
from __future__ import annotations

import numpy as np

RHO_EPS = 1e-8


def modified_logistic(x: float | np.ndarray) -> float | np.ndarray:
    """Lambda(x) = (1 - exp(-x)) / (1 + exp(-x)). Maps R -> (-1, 1)."""
    # tanh(x/2) is the same thing and numerically stable for large |x|.
    return np.tanh(np.asarray(x, dtype=float) / 2.0)


def _inverse_modified_logistic(rho: float) -> float:
    """Inverse of Lambda: 2 * atanh(rho). Used to seed rho_tilde from rho_0."""
    r = float(np.clip(rho, -1.0 + RHO_EPS, 1.0 - RHO_EPS))
    return float(2.0 * np.arctanh(r))


def iterate_rho(
    *,
    psi_values: np.ndarray,
    omega: float,
    alpha: float,
    beta: float,
    rho_initial: float,
) -> np.ndarray:
    """Iterate the recursion through `psi_values` (length T).

    Returns an array of length T+1: index 0 is `rho_initial`, index t (>= 1)
    is rho at step t, formed from psi_values[t-1].

    The recursion is:
        rho_tilde[t] = omega + beta * rho_tilde[t-1] + alpha * psi[t-1]

    This is an IIR filter with feed-forward coefficient alpha and feedback
    coefficient beta. scipy.signal.lfilter runs this in compiled C code,
    bypassing the Python for-loop overhead while preserving the exact
    sequential semantics.

    The initial condition rho_tilde_0 is encoded via lfilter's `zi` (initial
    state) parameter. The constant omega term is handled by prepending it to
    the filtered psi signal, then applying lfilter to the combined input.
    """
    from scipy.signal import lfilter
    psi = np.asarray(psi_values, dtype=float)
    if psi.ndim != 1:
        raise ValueError(f"psi_values must be 1-D; got shape {psi.shape}")
    T = len(psi)
    rho_tilde_0 = _inverse_modified_logistic(rho_initial)

    if T == 0:
        out = np.array([modified_logistic(rho_tilde_0)])
        np.clip(out, -1.0 + RHO_EPS, 1.0 - RHO_EPS, out=out)
        return out

    # The recurrence rho_tilde[t] = omega + beta*rho_tilde[t-1] + alpha*psi[t-1]
    # is an AR(1) IIR filter applied to the input signal (omega + alpha*psi).
    # lfilter(b=[1], a=[1, -beta], x=input, zi=[rho_tilde_0]) computes:
    #   y[t] = x[t] + beta * y[t-1]  (with y[-1] = rho_tilde_0)
    # We set x[t] = omega + alpha * psi[t] (the combined drive signal), then
    # the output y[t] is rho_tilde[t+1] (one step ahead of the index).
    #
    # Output shape: lfilter gives T values y[0..T-1].
    #   y[0] = omega + alpha*psi[0] + beta*rho_tilde_0  = rho_tilde[1]
    #   y[1] = omega + alpha*psi[1] + beta*y[0]         = rho_tilde[2]
    #   ...
    #   y[T-1] = rho_tilde[T]
    #
    # So rho_traj[0] = modified_logistic(rho_tilde_0)
    #    rho_traj[t] = modified_logistic(y[t-1])  for t=1..T
    x_drive = omega + alpha * psi  # shape (T,)
    # scipy lfilter Direct Form II: y[0] = x[0] + zi[0], so zi[0] = beta*rho_tilde_0
    # encodes the initial memory (the prior output scaled by the feedback coeff).
    y_tilde, _ = lfilter([1.0], [1.0, -beta], x_drive, zi=np.array([beta * rho_tilde_0]))

    rho_tilde_all = np.empty(T + 1, dtype=float)
    rho_tilde_all[0] = rho_tilde_0
    rho_tilde_all[1:] = y_tilde

    out = np.asarray(modified_logistic(rho_tilde_all))
    # Numerical guard: should be impossible by construction.
    np.clip(out, -1.0 + RHO_EPS, 1.0 - RHO_EPS, out=out)
    return out
