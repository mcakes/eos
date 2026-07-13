"""Bivariate Student-t copula with constant rho and degrees-of-freedom."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.special import gammaln
from scipy.stats import t as student_t

from eos.analytics.copulas._h_numeric import H_EPS, check_leg, orient
from eos.analytics.copulas.base import Leg

RHO_EPS = 1e-8
DF_MIN = 2.1


@dataclass(frozen=True)
class StudentTCopula:
    rho: float
    df: float

    def __post_init__(self) -> None:
        if not -1.0 + RHO_EPS <= self.rho <= 1.0 - RHO_EPS:
            raise ValueError(f"rho must lie in (-1, 1); got {self.rho}")
        if self.df < DF_MIN:
            raise ValueError(f"df must be >= {DF_MIN}; got {self.df}")

    def logpdf_uv(self, u: float, v: float) -> float:
        nu = self.df
        rho = self.rho
        zu = float(student_t.ppf(u, nu))
        zv = float(student_t.ppf(v, nu))
        one_minus_r2 = 1.0 - rho * rho
        quad = (zu * zu - 2.0 * rho * zu * zv + zv * zv) / one_minus_r2
        return (
            gammaln((nu + 2.0) / 2.0)
            + gammaln(nu / 2.0)
            - 2.0 * gammaln((nu + 1.0) / 2.0)
            - 0.5 * float(np.log(one_minus_r2))
            - ((nu + 2.0) / 2.0) * float(np.log(1.0 + quad / nu))
            + ((nu + 1.0) / 2.0) * float(
                np.log(1.0 + zu * zu / nu) + np.log(1.0 + zv * zv / nu)
            )
        )

    def sample(
        self, n: int, rng: np.random.Generator,
    ) -> np.ndarray:
        if n <= 0:
            raise ValueError(f"n must be positive; got {n}")
        cov = np.array([[1.0, self.rho], [self.rho, 1.0]])
        z = rng.multivariate_normal(mean=[0.0, 0.0], cov=cov, size=n)
        w = rng.chisquare(self.df, size=n) / self.df
        x = z / np.sqrt(w)[:, None]
        return student_t.cdf(x, self.df)

    def lower_tail_dependence(self) -> float:
        arg = -np.sqrt((self.df + 1.0) * (1.0 - self.rho) / (1.0 + self.rho))
        return 2.0 * float(student_t.cdf(arg, self.df + 1.0))

    def upper_tail_dependence(self) -> float:
        arg = np.sqrt((self.df + 1.0) * (1.0 - self.rho) / (1.0 + self.rho))
        return 2.0 * float(student_t.sf(arg, self.df + 1.0))

    def _conditional_scale(self, z_cond: np.ndarray) -> np.ndarray:
        """SD of the t-conditional. Unlike the Gaussian case this depends on
        the conditioning value: an extreme z_c inflates the scale, which is
        exactly the mechanism behind the t-copula's tail dependence."""
        nu = self.df
        return np.sqrt(
            (nu + z_cond ** 2) * (1.0 - self.rho ** 2) / (nu + 1.0)
        )

    def h_func(
        self, u: np.ndarray, v: np.ndarray, *, given: Leg,
    ) -> np.ndarray:
        """Closed form. Exchangeable, so the direction only swaps arguments.
        Note the conditional is t with ν+1 d.o.f., not ν."""
        target, cond = orient(u, v, given)
        nu = self.df
        z_t = student_t.ppf(np.clip(target, H_EPS, 1.0 - H_EPS), nu)
        z_c = student_t.ppf(np.clip(cond, H_EPS, 1.0 - H_EPS), nu)
        arg = (z_t - self.rho * z_c) / self._conditional_scale(z_c)
        return np.asarray(student_t.cdf(arg, nu + 1.0), dtype=float)

    def h_inv(
        self, p: np.ndarray, conditioning: np.ndarray, *, given: Leg,
    ) -> np.ndarray:
        check_leg(given)
        nu = self.df
        z_c = student_t.ppf(
            np.clip(conditioning, H_EPS, 1.0 - H_EPS), nu,
        )
        z_p = student_t.ppf(np.clip(p, H_EPS, 1.0 - H_EPS), nu + 1.0)
        z_t = z_p * self._conditional_scale(z_c) + self.rho * z_c
        return np.asarray(student_t.cdf(z_t, nu), dtype=float)


# ---- Time-varying recursion fit -------------------------------------------

from scipy.optimize import minimize  # noqa: E402
from scipy.stats import norm  # noqa: E402

from eos.analytics.copulas._pit import psi_student_t, validate_pit  # noqa: E402
from eos.analytics.copulas._rho_recursion import iterate_rho  # noqa: E402

_OMEGA_X0 = 0.01
_ALPHA_X0 = 0.05
_BETA_X0 = 0.90
_LOG_DF_MINUS_2_X0 = float(np.log(6.0))   # df ~ 8
_FEASIBILITY_EPS = 1e-4


@dataclass(frozen=True)
class StudentTCopulaRecursionFit:
    omega: float
    alpha: float
    beta: float
    df: float
    rho_initial: float
    rho_trajectory: np.ndarray
    log_likelihood: float
    n_obs: int


def _t_recursion_nll(
    params: np.ndarray, u: np.ndarray, v: np.ndarray, rho_initial: float,
) -> float:
    omega, alpha, beta = float(params[0]), float(params[1]), float(params[2])
    df = float(np.exp(params[3]) + 2.0)   # df > 2 always
    if alpha < 0 or beta < 0 or alpha + beta >= 1.0 - _FEASIBILITY_EPS:
        return 1e12
    psi = psi_student_t(u, v, df)
    rho_traj = iterate_rho(
        psi_values=psi[:-1], omega=omega, alpha=alpha, beta=beta,
        rho_initial=rho_initial,
    )
    nll = 0.0
    for t in range(len(u)):
        nll -= StudentTCopula(rho=float(rho_traj[t]), df=df).logpdf_uv(
            float(u[t]), float(v[t]),
        )
    return float(nll)


def fit_student_t_copula_recursion(
    u: np.ndarray, v: np.ndarray,
) -> StudentTCopulaRecursionFit:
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
    # Seed rho_initial from sample correlation of normal scores (cheap; the
    # recursion adapts away from this quickly).
    z = np.column_stack([
        norm.ppf(np.clip(u, 1e-8, 1.0 - 1e-8)),
        norm.ppf(np.clip(v, 1e-8, 1.0 - 1e-8)),
    ])
    rho_initial = float(np.corrcoef(z[:, 0], z[:, 1])[0, 1])
    rho_initial = float(np.clip(rho_initial, -1.0 + RHO_EPS, 1.0 - RHO_EPS))
    x0 = np.array([
        _OMEGA_X0, _ALPHA_X0, _BETA_X0, _LOG_DF_MINUS_2_X0,
    ])
    bounds = [
        (-5.0, 5.0), (1e-6, 0.5), (1e-6, 0.999),
        (float(np.log(0.1)), float(np.log(100.0))),
    ]
    result = minimize(
        _t_recursion_nll, x0=x0, args=(u, v, rho_initial),
        method="L-BFGS-B", bounds=bounds,
        options={"maxiter": 500, "ftol": 1e-8},
    )
    if not result.success:
        raise RuntimeError(
            f"Student-t copula recursion fit did not converge: "
            f"{result.message}"
        )
    omega, alpha, beta = (
        float(result.x[0]), float(result.x[1]), float(result.x[2]),
    )
    df = float(np.exp(result.x[3]) + 2.0)
    if df < DF_MIN:
        raise ValueError(
            f"fitted df={df:.3f} below minimum {DF_MIN}"
        )
    psi = psi_student_t(u, v, df)
    rho_traj = iterate_rho(
        psi_values=psi[:-1], omega=omega, alpha=alpha, beta=beta,
        rho_initial=rho_initial,
    )
    return StudentTCopulaRecursionFit(
        omega=omega, alpha=alpha, beta=beta, df=df,
        rho_initial=rho_initial,
        rho_trajectory=rho_traj,
        log_likelihood=-float(result.fun),
        n_obs=len(u),
    )
