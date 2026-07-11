"""Bivariate Clayton copula (0° rotation) with theta > 0.

Archimedean copula with generator phi(t) = (t^-theta - 1) / theta.
Has lower tail dependence lambda_L = 2^(-1/theta) and zero upper TD.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize

from eos.analytics.copulas._pit import psi_clayton, validate_pit
from eos.analytics.copulas._theta_recursion import (
    THETA_MAX,
    THETA_MIN,
    iterate_theta,
)

_FEASIBILITY_EPS = 1e-4

# Clamp for u, v before u^-theta to avoid overflow at boundaries.
_UV_EPS = 1e-12


def _clayton_logpdf(u: float, v: float, theta: float) -> float:
    """Single-point log copula density, stable for large theta.

    When theta is large, u^{-theta} and v^{-theta} overflow in float64.
    We compute log(u^{-theta} + v^{-theta} - 1) in log-space to avoid this.
    """
    u_c = min(max(u, _UV_EPS), 1.0 - _UV_EPS)
    v_c = min(max(v, _UV_EPS), 1.0 - _UV_EPS)
    log1pt = math.log1p(theta)
    log_u = math.log(u_c)
    log_v = math.log(v_c)
    log_uv = log_u + log_v
    # log(u^{-theta}) = -theta * log(u), similarly for v
    log_a = -theta * log_u   # log(u^{-theta}) — positive since log(u) < 0
    log_b = -theta * log_v   # log(v^{-theta})
    # log(u^{-theta} + v^{-theta} - 1): use log-sum-exp, then subtract 1.
    # Since u,v in (0,1), u^{-theta} >= 1 and v^{-theta} >= 1, so the
    # sum >= 2, meaning inner = sum - 1 >= 1.  Safe to compute as:
    #   inner = exp(log_a) + exp(log_b) - 1
    # but this overflows.  Instead compute log(inner) via:
    #   log(inner) = log_a + log(1 + exp(log_b - log_a) - exp(-log_a))
    # where log_a >= log_b (WLOG after possible swap).
    if log_a < log_b:
        log_a, log_b = log_b, log_a
    # Now log_a >= log_b.  inner = exp(log_a) * (1 + exp(log_b - log_a) - exp(-log_a))
    # For large log_a the exp(-log_a) term vanishes; log_b - log_a <= 0 so that term is fine.
    bracket = 1.0 + math.exp(log_b - log_a) - math.exp(-log_a)
    if bracket <= 0.0:
        # Numerically degenerate; return a large penalty
        return -1e10
    log_inner = log_a + math.log(bracket)
    return (
        log1pt
        + (-theta - 1.0) * log_uv
        + (-1.0 / theta - 2.0) * log_inner
    )


@dataclass(frozen=True)
class ClaytonCopula:
    theta: float

    def __post_init__(self) -> None:
        if self.theta < THETA_MIN:
            raise ValueError(
                f"theta must be >= {THETA_MIN}; got {self.theta}"
            )

    def logpdf_uv(self, u: float, v: float) -> float:
        return _clayton_logpdf(u, v, self.theta)

    def sample(
        self, n: int, rng: np.random.Generator,
    ) -> np.ndarray:
        if n <= 0:
            raise ValueError(f"n must be positive; got {n}")
        theta = self.theta
        u = rng.uniform(0.0, 1.0, size=n)
        w = rng.uniform(0.0, 1.0, size=n)
        # Conditional-inverse sampling: v = (u^-theta (w^(-theta/(1+theta)) - 1) + 1)^(-1/theta)
        inner = u ** (-theta) * (w ** (-theta / (1.0 + theta)) - 1.0) + 1.0
        v = inner ** (-1.0 / theta)
        return np.column_stack([u, v])

    def lower_tail_dependence(self) -> float:
        return float(2.0 ** (-1.0 / self.theta))

    def upper_tail_dependence(self) -> float:
        return 0.0


# ---- Time-varying recursion fit -----------------------------------------

@dataclass(frozen=True)
class ClaytonCopulaRecursionFit:
    omega: float
    alpha: float
    beta: float
    theta_initial: float
    theta_trajectory: np.ndarray   # length n_obs + 1
    log_likelihood: float
    n_obs: int


def _clayton_recursion_nll(
    params: np.ndarray, u: np.ndarray, v: np.ndarray, theta_initial: float,
) -> float:
    omega, alpha, beta = float(params[0]), float(params[1]), float(params[2])
    if alpha < 0 or beta < 0 or beta >= 1.0 - _FEASIBILITY_EPS:
        return 1e12
    psi = psi_clayton(u, v)
    theta_traj = iterate_theta(
        psi_values=psi[:-1], omega=omega, alpha=alpha, beta=beta,
        theta_initial=theta_initial,
    )
    nll = 0.0
    for t in range(len(u)):
        nll -= _clayton_logpdf(
            float(u[t]), float(v[t]), float(theta_traj[t]),
        )
    return float(nll)


def _initial_theta_from_kendall_tau(u: np.ndarray, v: np.ndarray) -> float:
    """Method-of-moments seed: theta = 2 tau / (1 - tau) from sample Kendall's tau."""
    from scipy.stats import kendalltau
    tau, _ = kendalltau(u, v)
    tau = float(np.clip(tau, 1e-3, 1.0 - 1e-3))
    return float(2.0 * tau / (1.0 - tau))


def fit_clayton_copula_recursion(
    u: np.ndarray, v: np.ndarray,
) -> ClaytonCopulaRecursionFit:
    """Fit Patton time-varying Clayton copula on PIT sequence (u, v)."""
    u = validate_pit(u, "u")
    v = validate_pit(v, "v")
    if len(u) != len(v):
        raise ValueError(
            f"u and v must have the same length; got {len(u)} vs {len(v)}"
        )
    if len(u) < 50:
        raise ValueError(
            f"too short for stable recursion fit; need >= 50 obs, got {len(u)}"
        )
    theta_initial = max(
        THETA_MIN, min(THETA_MAX, _initial_theta_from_kendall_tau(u, v)),
    )
    x0 = np.array([0.0, 0.01, 0.95])
    bounds = [(-5.0, 5.0), (1e-6, 1.0), (1e-6, 0.999)]
    result = minimize(
        _clayton_recursion_nll, x0=x0, args=(u, v, theta_initial),
        method="L-BFGS-B", bounds=bounds,
        options={"maxiter": 300, "ftol": 1e-8},
    )
    if not result.success:
        raise RuntimeError(
            f"Clayton copula recursion fit did not converge: {result.message}"
        )
    omega, alpha, beta = (
        float(result.x[0]), float(result.x[1]), float(result.x[2]),
    )
    psi = psi_clayton(u, v)
    # Pass the full psi (length n) so iterate_theta returns n+1 entries.
    theta_traj = iterate_theta(
        psi_values=psi, omega=omega, alpha=alpha, beta=beta,
        theta_initial=theta_initial,
    )
    return ClaytonCopulaRecursionFit(
        omega=omega, alpha=alpha, beta=beta,
        theta_initial=theta_initial,
        theta_trajectory=theta_traj,
        log_likelihood=-float(result.fun),
        n_obs=len(u),
    )
