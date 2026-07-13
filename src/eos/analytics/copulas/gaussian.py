"""Bivariate Gaussian copula with constant rho."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.stats import norm

from eos.analytics.copulas._h_numeric import H_EPS, check_leg, orient
from eos.analytics.copulas.base import Leg

RHO_EPS = 1e-8


@dataclass(frozen=True)
class GaussianCopula:
    rho: float

    def __post_init__(self) -> None:
        if not -1.0 + RHO_EPS <= self.rho <= 1.0 - RHO_EPS:
            raise ValueError(
                f"rho must lie in (-1, 1); got {self.rho}"
            )

    def logpdf_uv(self, u: float, v: float) -> float:
        zu = float(norm.ppf(u))
        zv = float(norm.ppf(v))
        r = self.rho
        one_minus_r2 = 1.0 - r * r
        quad = (r * r * (zu * zu + zv * zv) - 2.0 * r * zu * zv) / one_minus_r2
        return -0.5 * float(np.log(one_minus_r2)) - 0.5 * quad

    def sample(
        self, n: int, rng: np.random.Generator,
    ) -> np.ndarray:
        if n <= 0:
            raise ValueError(f"n must be positive; got {n}")
        cov = np.array([[1.0, self.rho], [self.rho, 1.0]])
        z = rng.multivariate_normal(mean=[0.0, 0.0], cov=cov, size=n)
        return norm.cdf(z)

    def lower_tail_dependence(self) -> float:
        return 0.0

    def upper_tail_dependence(self) -> float:
        return 0.0

    def h_func(
        self, u: np.ndarray, v: np.ndarray, *, given: Leg,
    ) -> np.ndarray:
        """Closed form. Gaussian is exchangeable, so both directions share
        one formula and only the roles of the arguments swap."""
        target, cond = orient(u, v, given)
        z_t = norm.ppf(np.clip(target, H_EPS, 1.0 - H_EPS))
        z_c = norm.ppf(np.clip(cond, H_EPS, 1.0 - H_EPS))
        sd = np.sqrt(1.0 - self.rho ** 2)
        return np.asarray(norm.cdf((z_t - self.rho * z_c) / sd), dtype=float)

    def h_inv(
        self, p: np.ndarray, conditioning: np.ndarray, *, given: Leg,
    ) -> np.ndarray:
        check_leg(given)
        z_p = norm.ppf(np.clip(p, H_EPS, 1.0 - H_EPS))
        z_c = norm.ppf(np.clip(conditioning, H_EPS, 1.0 - H_EPS))
        sd = np.sqrt(1.0 - self.rho ** 2)
        return np.asarray(norm.cdf(z_p * sd + self.rho * z_c), dtype=float)


# ---- Time-varying recursion fit -------------------------------------------

from scipy.optimize import minimize  # noqa: E402

from eos.analytics.copulas._pit import clamp_pit, psi_gaussian, validate_pit  # noqa: E402
from eos.analytics.copulas._rho_recursion import iterate_rho  # noqa: E402

_OMEGA_X0 = 0.01
_ALPHA_X0 = 0.05
_BETA_X0 = 0.90
_FEASIBILITY_EPS = 1e-4


@dataclass(frozen=True)
class GaussianCopulaRecursionFit:
    omega: float
    alpha: float
    beta: float
    rho_initial: float
    rho_trajectory: np.ndarray   # length n_obs + 1
    log_likelihood: float
    n_obs: int


def _gaussian_recursion_nll(
    params: np.ndarray, u: np.ndarray, v: np.ndarray, rho_initial: float,
) -> float:
    omega, alpha, beta = float(params[0]), float(params[1]), float(params[2])
    if alpha < 0 or beta < 0 or alpha + beta >= 1.0 - _FEASIBILITY_EPS:
        return 1e12
    psi = psi_gaussian(u, v)
    # rho_t uses psi_{t-1}; align so rho[t] scores obs[t].
    rho_traj = iterate_rho(
        psi_values=psi[:-1], omega=omega, alpha=alpha, beta=beta,
        rho_initial=rho_initial,
    )
    nll = 0.0
    for t in range(len(u)):
        nll -= GaussianCopula(rho=float(rho_traj[t])).logpdf_uv(
            float(u[t]), float(v[t]),
        )
    return float(nll)


def fit_gaussian_copula_recursion(
    u: np.ndarray, v: np.ndarray,
) -> GaussianCopulaRecursionFit:
    """Fit Patton time-varying Gaussian copula on PIT sequence (u, v)."""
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
    z = np.column_stack(
        [norm.ppf(clamp_pit(u)), norm.ppf(clamp_pit(v))],
    )
    rho_initial = float(np.corrcoef(z[:, 0], z[:, 1])[0, 1])
    rho_initial = float(np.clip(rho_initial, -1.0 + RHO_EPS, 1.0 - RHO_EPS))
    x0 = np.array([_OMEGA_X0, _ALPHA_X0, _BETA_X0])
    bounds = [(-5.0, 5.0), (1e-6, 0.5), (1e-6, 0.999)]
    result = minimize(
        _gaussian_recursion_nll, x0=x0, args=(u, v, rho_initial),
        method="L-BFGS-B", bounds=bounds,
        options={"maxiter": 300, "ftol": 1e-8},
    )
    if not result.success:
        raise RuntimeError(
            f"Gaussian copula recursion fit did not converge: {result.message}"
        )
    omega, alpha, beta = (
        float(result.x[0]), float(result.x[1]), float(result.x[2]),
    )
    psi = psi_gaussian(u, v)
    rho_traj = iterate_rho(
        psi_values=psi[:-1], omega=omega, alpha=alpha, beta=beta,
        rho_initial=rho_initial,
    )
    return GaussianCopulaRecursionFit(
        omega=omega, alpha=alpha, beta=beta,
        rho_initial=rho_initial,
        rho_trajectory=rho_traj,
        log_likelihood=-float(result.fun),
        n_obs=len(u),
    )
