"""Scalar HEAVY recursion for a single asset.

Fresh scalar implementation; not a d=1 reduction of the matrix-valued
`_heavy_recursion.py`. Fits the H equation only (Gaussian QMLE on returns
under H_t with covariance targeting). The M equation is not needed because
pair-copula forecasters consume realized variance from the data path
directly.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize

_FEASIBILITY_EPS = 1e-4
_DEFAULT_X0 = (0.05, 0.9)
_BOUNDS = [(1e-6, 0.999), (1e-6, 0.999)]


@dataclass(frozen=True)
class HEAVYUnivariateFit:
    alpha: float
    beta: float
    h_bar: float
    h_last: float
    log_likelihood: float
    n_obs: int


def step_h(
    *, h_prev: float, rc_prev: float, alpha: float, beta: float, h_bar: float,
) -> float:
    """One scalar HEAVY-H step: h_t = (1-α-β)·h_bar + α·rc_{t-1} + β·h_{t-1}."""
    if alpha < 0 or beta < 0:
        raise ValueError(
            f"alpha and beta must be non-negative; got alpha={alpha}, beta={beta}"
        )
    if alpha + beta >= 1.0 - _FEASIBILITY_EPS:
        raise ValueError(
            f"alpha+beta must be < 1; got {alpha + beta}"
        )
    if h_bar <= 0:
        raise ValueError(f"h_bar must be positive; got {h_bar}")
    return (1.0 - alpha - beta) * h_bar + alpha * rc_prev + beta * h_prev


def _iterate_h(
    rc: np.ndarray, *, alpha: float, beta: float, h_bar: float,
) -> np.ndarray:
    n = len(rc)
    out = np.empty(n + 1)
    out[0] = h_bar
    for t in range(n):
        out[t + 1] = (
            (1.0 - alpha - beta) * h_bar + alpha * rc[t] + beta * out[t]
        )
    return out


def _nll(
    params: np.ndarray, returns: np.ndarray, rc: np.ndarray, h_bar: float,
) -> float:
    alpha, beta = float(params[0]), float(params[1])
    if alpha < 0 or beta < 0 or alpha + beta >= 1.0 - _FEASIBILITY_EPS:
        return 1e12
    h_traj = _iterate_h(rc, alpha=alpha, beta=beta, h_bar=h_bar)
    nll = 0.0
    for t in range(len(returns)):
        h_t = h_traj[t]
        if h_t <= 0:
            return 1e12
        nll += 0.5 * (
            float(np.log(h_t))
            + float(returns[t]) * float(returns[t]) / h_t
        )
    return nll


def fit_heavy_univariate(
    *, returns: np.ndarray, rc_series: np.ndarray,
    max_iter: int = 300, tol: float = 1e-8,
) -> HEAVYUnivariateFit:
    r = np.asarray(returns, dtype=float)
    rc = np.asarray(rc_series, dtype=float)
    if r.shape != rc.shape or r.ndim != 1:
        raise ValueError(
            f"returns and rc_series must be 1-D with equal length; got "
            f"{r.shape} vs {rc.shape}"
        )
    if not (np.isfinite(r).all() and np.isfinite(rc).all()):
        raise ValueError("returns and rc_series must be finite")
    if (rc <= 0).any():
        raise ValueError("rc_series values must be positive")
    h_bar = float(rc.mean())
    result = minimize(
        _nll, x0=np.array(_DEFAULT_X0), args=(r, rc, h_bar),
        method="L-BFGS-B", bounds=_BOUNDS,
        options={"maxiter": max_iter, "ftol": tol},
    )
    if not result.success:
        raise RuntimeError(
            f"HEAVY univariate fit did not converge: {result.message}"
        )
    alpha, beta = float(result.x[0]), float(result.x[1])
    h_traj = _iterate_h(rc, alpha=alpha, beta=beta, h_bar=h_bar)
    return HEAVYUnivariateFit(
        alpha=alpha, beta=beta, h_bar=h_bar,
        h_last=float(h_traj[-1]),
        log_likelihood=-float(result.fun),
        n_obs=len(r),
    )
