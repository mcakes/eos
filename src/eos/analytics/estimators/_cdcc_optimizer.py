"""QMLE for cDCC parameters (alpha, beta) with correlation targeting."""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize

from eos.analytics.estimators._cdcc_recursion import cdcc_step, correlation_from_q
from eos.analytics.estimators.exceptions import DCCOptimizationFailed

# bounds and starting point — standard cDCC defaults for daily/intraday data
_DEFAULT_X0 = (0.05, 0.9)
_BOUNDS = [(1e-6, 0.999), (1e-6, 0.999)]
_FEASIBILITY_EPS = 1e-4   # require alpha + beta <= 1 - eps


def _negative_log_likelihood(
    params: np.ndarray, z: np.ndarray, q_bar: np.ndarray,
) -> float:
    alpha, beta = float(params[0]), float(params[1])
    if alpha < 0 or beta < 0 or alpha + beta >= 1.0 - _FEASIBILITY_EPS:
        return 1e12
    n_obs = z.shape[0]
    q = q_bar.copy()
    nll = 0.0
    for t in range(n_obs):
        r = correlation_from_q(q)
        try:
            sign, logdet = np.linalg.slogdet(r)
            if sign <= 0:
                return 1e12
            r_inv = np.linalg.inv(r)
        except np.linalg.LinAlgError:
            return 1e12
        z_t = z[t]
        nll += 0.5 * (logdet + z_t @ r_inv @ z_t - z_t @ z_t)
        q = cdcc_step(q, z_t, q_bar=q_bar, alpha=alpha, beta=beta)
    return float(nll)


def optimize_cdcc_params(
    z: np.ndarray,
    *,
    q_bar: np.ndarray,
    max_iter: int = 200,
    tol: float = 1e-7,
) -> tuple[float, float, float]:
    """Estimate (alpha, beta) by QMLE under cDCC dynamics.

    `z` is the standardised-residual matrix shape (T, n).
    `q_bar` is the unconditional Q (typically the sample correlation of z).

    Returns (alpha, beta, log_likelihood).
    Raises DCCOptimizationFailed if `q_bar` is not PD or the optimizer cannot
    find a feasible interior point.
    """
    eigs = np.linalg.eigvalsh(q_bar)
    if eigs.min() <= 0:
        raise DCCOptimizationFailed(
            f"q_bar is not positive-definite (min eig {eigs.min():.3e})"
        )

    result = minimize(
        _negative_log_likelihood,
        x0=np.array(_DEFAULT_X0),
        args=(z, q_bar),
        method="L-BFGS-B",
        bounds=_BOUNDS,
        options={"maxiter": max_iter, "ftol": tol},
    )

    if not result.success:
        raise DCCOptimizationFailed(
            f"L-BFGS-B did not converge: {result.message}"
        )
    alpha, beta = float(result.x[0]), float(result.x[1])
    if alpha + beta >= 1.0 - _FEASIBILITY_EPS:
        raise DCCOptimizationFailed(
            f"infeasible solution: alpha+beta={alpha+beta:.4f} >= 1"
        )
    log_likelihood = -float(result.fun)
    return alpha, beta, log_likelihood
