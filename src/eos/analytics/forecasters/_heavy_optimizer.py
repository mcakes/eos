"""Two-step QMLE for scalar HEAVY-RR (Noureldin-Shephard-Sheppard 2012).

`fit_h_equation` maximises the Gaussian log-likelihood of daily returns
under the H_t recursion. `fit_m_equation` maximises a Wishart-style
log-likelihood for the realized cov series under the M_t recursion.

Both use covariance targeting (caller supplies h_bar / m_bar — typically
the sample mean of rc_history) and L-BFGS-B with bounds. An additional
manual feasibility check enforces alpha + beta <= 1 - eps.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize

from eos.analytics.estimators.exceptions import HEAVYOptimizationFailed
from eos.analytics.forecasters._heavy_recursion import iterate_heavy_state

_DEFAULT_X0 = (0.05, 0.9)
_BOUNDS = [(1e-6, 0.999), (1e-6, 0.999)]
_FEASIBILITY_EPS = 1e-4


def _check_pd(matrix: np.ndarray, name: str) -> None:
    eigs = np.linalg.eigvalsh(matrix)
    if eigs.min() <= 0:
        raise HEAVYOptimizationFailed(
            f"{name} is not positive-definite (min eig {eigs.min():.3e})"
        )


def _gaussian_nll(
    params: np.ndarray, returns: np.ndarray, rc_history: np.ndarray,
    h_bar: np.ndarray,
) -> float:
    alpha, beta = float(params[0]), float(params[1])
    if alpha < 0 or beta < 0 or alpha + beta >= 1.0 - _FEASIBILITY_EPS:
        return 1e12
    trajectory = iterate_heavy_state(
        rc_history, target=h_bar, alpha=alpha, beta=beta,
    )
    # H_t (the prediction for time t) is trajectory[t]; observation r_t is
    # returns[t]. Score the Gaussian density of r_t under H_t for t = 0..n-1.
    nll = 0.0
    for t in range(len(returns)):
        h_t = trajectory[t]
        try:
            sign, logdet = np.linalg.slogdet(h_t)
            if sign <= 0:
                return 1e12
            inv = np.linalg.inv(h_t)
        except np.linalg.LinAlgError:
            return 1e12
        r_t = returns[t]
        nll += 0.5 * (logdet + r_t @ inv @ r_t)
    return float(nll)


def _wishart_nll(
    params: np.ndarray, rc_history: np.ndarray, m_bar: np.ndarray,
) -> float:
    alpha, beta = float(params[0]), float(params[1])
    if alpha < 0 or beta < 0 or alpha + beta >= 1.0 - _FEASIBILITY_EPS:
        return 1e12
    trajectory = iterate_heavy_state(
        rc_history, target=m_bar, alpha=alpha, beta=beta,
    )
    # M_t (prediction for time t) is trajectory[t]; observation RC_t is
    # rc_history[t]. Score Wishart-style nll: log|M| + tr(M^-1 RC).
    nll = 0.0
    for t in range(len(rc_history)):
        m_t = trajectory[t]
        try:
            sign, logdet = np.linalg.slogdet(m_t)
            if sign <= 0:
                return 1e12
            inv = np.linalg.inv(m_t)
        except np.linalg.LinAlgError:
            return 1e12
        nll += 0.5 * (logdet + np.trace(inv @ rc_history[t]))
    return float(nll)


def fit_h_equation(
    daily_returns: np.ndarray,
    rc_history: np.ndarray,
    *,
    h_bar: np.ndarray,
    max_iter: int = 200,
    tol: float = 1e-7,
) -> tuple[float, float, float]:
    """Estimate (alpha, beta) by Gaussian QMLE on daily returns under H_t.
    Returns (alpha, beta, log_likelihood). Raises HEAVYOptimizationFailed."""
    _check_pd(h_bar, "h_bar")
    result = minimize(
        _gaussian_nll,
        x0=np.array(_DEFAULT_X0),
        args=(daily_returns, rc_history, h_bar),
        method="L-BFGS-B",
        bounds=_BOUNDS,
        options={"maxiter": max_iter, "ftol": tol},
    )
    if not result.success:
        raise HEAVYOptimizationFailed(
            f"H-equation L-BFGS-B did not converge: {result.message}"
        )
    alpha, beta = float(result.x[0]), float(result.x[1])
    if alpha + beta >= 1.0 - _FEASIBILITY_EPS:
        raise HEAVYOptimizationFailed(
            f"H-equation infeasible: alpha+beta={alpha + beta:.4f} >= 1"
        )
    return alpha, beta, -float(result.fun)


def fit_m_equation(
    rc_history: np.ndarray,
    *,
    m_bar: np.ndarray,
    max_iter: int = 200,
    tol: float = 1e-7,
) -> tuple[float, float, float]:
    """Estimate (alpha*, beta*) by Wishart-style QMLE on the RC series.
    Returns (alpha*, beta*, log_likelihood)."""
    _check_pd(m_bar, "m_bar")
    result = minimize(
        _wishart_nll,
        x0=np.array(_DEFAULT_X0),
        args=(rc_history, m_bar),
        method="L-BFGS-B",
        bounds=_BOUNDS,
        options={"maxiter": max_iter, "ftol": tol},
    )
    if not result.success:
        raise HEAVYOptimizationFailed(
            f"M-equation L-BFGS-B did not converge: {result.message}"
        )
    alpha, beta = float(result.x[0]), float(result.x[1])
    if alpha + beta >= 1.0 - _FEASIBILITY_EPS:
        raise HEAVYOptimizationFailed(
            f"M-equation infeasible: alpha+beta={alpha + beta:.4f} >= 1"
        )
    return alpha, beta, -float(result.fun)
