"""Pair-copula forecaster with HEAVY scalar marginals.

Same shape as `pair_copula_garch` but the marginal vol process is scalar
HEAVY (driven by realized variance). The caller supplies per-step realized
variance alongside returns at both fit time and filter time — same pattern
as the existing multivariate `HEAVYPathForecaster`.
"""
from __future__ import annotations

from collections.abc import Hashable, Iterator
from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd
from scipy.stats import norm

from eos.analytics.copulas._dispatch import CopulaKind, build_copula, psi_for
from eos.analytics.copulas._pit import clamp_pit
from eos.analytics.copulas._rho_recursion import modified_logistic
from eos.analytics.copulas._theta_recursion import THETA_MAX, THETA_MIN
from eos.analytics.copulas.base import BivariateCopula
from eos.analytics.copulas.gaussian import fit_gaussian_copula_recursion
from eos.analytics.copulas.nmvm import (
    MVMixingDistribution,
    NMVMCopula,
    NMVMStaticFit,
    fit_nmvm_static,
)
from eos.analytics.copulas.student_t import fit_student_t_copula_recursion
from eos.analytics.density.pairwise import BivariateDensityForecast
from eos.analytics.forecasters._heavy_univariate import (
    HEAVYUnivariateFit,
    fit_heavy_univariate,
    step_h,
)


@dataclass(frozen=True)
class _FittedPairCopulaHEAVY:
    symbol_a: Hashable
    symbol_b: Hashable
    n_obs: int
    copula_kind: CopulaKind

    fit_a: HEAVYUnivariateFit
    fit_b: HEAVYUnivariateFit

    # Filter state: h_{T+1} per leg
    h_next_a: float
    h_next_b: float

    # Copula recursion state (optional: None for NMVM which is static)
    omega_c: float | None = None
    alpha_c: float | None = None
    beta_c: float | None = None
    df: float | None = None    # None for Gaussian, Clayton variants, and NMVM

    # Gaussian / Student-t / Skew-t: rho-based state
    rho_tilde_last: float | None = None
    psi_last: float | None = None
    rho_initial: float | None = None
    rho_trajectory: np.ndarray | None = None

    # Clayton / Clayton180 only: theta-based state
    theta_initial: float | None = None
    theta_trajectory: np.ndarray | None = None
    theta_tilde_last: float | None = None

    # Skew-t only (rho fields already set above)
    alpha_a: float | None = None
    alpha_b: float | None = None

    # NMVM only: static copula parameters
    nmvm_mixing: MVMixingDistribution | None = None
    nmvm_gamma: np.ndarray | None = None
    nmvm_correlation: np.ndarray | None = None
    nmvm_gamma_mode: Literal["vector", "scalar"] | None = None
    nmvm_log_likelihood: float | None = None

    def __post_init__(self) -> None:
        kind = self.copula_kind

        # NMVM short-circuit: static copula, no recursion fields.
        if kind == "nmvm":
            if (self.nmvm_mixing is None or self.nmvm_gamma is None
                    or self.nmvm_correlation is None or self.nmvm_gamma_mode is None):
                raise ValueError(
                    "copula_kind='nmvm' requires nmvm_mixing, nmvm_gamma, "
                    "nmvm_correlation, nmvm_gamma_mode"
                )
            for fname in (
                "omega_c", "alpha_c", "beta_c", "df", "psi_last",
                "rho_tilde_last", "rho_initial", "rho_trajectory",
                "theta_initial", "theta_trajectory", "theta_tilde_last",
                "alpha_a", "alpha_b",
            ):
                if getattr(self, fname) is not None:
                    raise ValueError(
                        f"copula_kind='nmvm' must not populate {fname}"
                    )
            return

        # For all recursion-based kinds, omega_c/alpha_c/beta_c are required.
        if self.omega_c is None or self.alpha_c is None or self.beta_c is None:
            raise ValueError(
                f"copula_kind={kind!r} requires omega_c, alpha_c, beta_c"
            )

        if kind in ("gaussian", "student_t", "skew_t"):
            if self.rho_tilde_last is None or self.rho_trajectory is None:
                raise ValueError(
                    f"copula_kind={kind!r} requires rho_tilde_last and rho_trajectory"
                )
            if self.theta_tilde_last is not None or self.theta_trajectory is not None:
                raise ValueError(
                    f"copula_kind={kind!r} must not populate theta_* fields"
                )
        elif kind in ("clayton", "clayton_180"):
            if self.theta_tilde_last is None or self.theta_trajectory is None:
                raise ValueError(
                    f"copula_kind={kind!r} requires theta_tilde_last and theta_trajectory"
                )
            if self.rho_tilde_last is not None or self.rho_trajectory is not None:
                raise ValueError(
                    f"copula_kind={kind!r} must not populate rho_* fields"
                )
        if kind == "skew_t" and (self.alpha_a is None or self.alpha_b is None):
            raise ValueError("copula_kind='skew_t' requires alpha_a and alpha_b")
        if kind != "skew_t" and (self.alpha_a is not None or self.alpha_b is not None):
            raise ValueError(f"copula_kind={kind!r} must not populate alpha_* fields")


def _h_traj(rc: np.ndarray, fit: HEAVYUnivariateFit) -> np.ndarray:
    out = np.empty(len(rc) + 1)
    out[0] = fit.h_bar
    for t in range(len(rc)):
        out[t + 1] = step_h(
            h_prev=out[t], rc_prev=float(rc[t]),
            alpha=fit.alpha, beta=fit.beta, h_bar=fit.h_bar,
        )
    return out


class PairCopulaHEAVYForecaster:
    def __init__(
        self, *, copula_kind: CopulaKind,
        mixing: MVMixingDistribution | None = None,
        gamma_mode: Literal["vector", "scalar"] = "vector",
    ) -> None:
        if copula_kind not in (
            "gaussian", "student_t", "clayton", "clayton_180", "skew_t", "nmvm",
        ):
            raise ValueError(
                f"copula_kind must be one of 'gaussian', 'student_t', 'clayton', "
                f"'clayton_180', 'skew_t', 'nmvm'; got {copula_kind!r}"
            )
        if copula_kind == "nmvm" and mixing is None:
            raise ValueError(
                "mixing is required when copula_kind='nmvm'"
            )
        if copula_kind != "nmvm" and mixing is not None:
            raise ValueError(
                f"mixing is only valid for copula_kind='nmvm', "
                f"got {copula_kind!r}"
            )
        self._copula_kind = copula_kind
        self._mixing = mixing
        self._gamma_mode = gamma_mode

    def fit(
        self, returns: pd.DataFrame, realized_variance: pd.DataFrame,
    ) -> _FittedPairCopulaHEAVY:
        if returns.shape[1] != 2 or realized_variance.shape[1] != 2:
            raise ValueError(
                "returns and realized_variance must each have exactly 2 columns"
            )
        if list(returns.columns) != list(realized_variance.columns):
            raise ValueError("returns and realized_variance must share columns")
        if len(returns) != len(realized_variance):
            raise ValueError(
                f"returns and realized_variance must have equal length; "
                f"got {len(returns)} vs {len(realized_variance)}"
            )
        if not returns.index.equals(realized_variance.index):
            raise ValueError(
                "returns.index and realized_variance.index must match exactly"
            )
        arr_r = returns.to_numpy(dtype=float)
        arr_rc = realized_variance.to_numpy(dtype=float)
        if not (np.isfinite(arr_r).all() and np.isfinite(arr_rc).all()):
            raise ValueError("returns and realized_variance must be finite")
        # Preserve the original column labels so the filter-time guard can match
        # observations by identity, not a stringified name.
        sym_a, sym_b = returns.columns[0], returns.columns[1]
        fit_a = fit_heavy_univariate(
            returns=arr_r[:, 0], rc_series=arr_rc[:, 0],
        )
        fit_b = fit_heavy_univariate(
            returns=arr_r[:, 1], rc_series=arr_rc[:, 1],
        )
        h_traj_a = _h_traj(arr_rc[:, 0], fit_a)
        h_traj_b = _h_traj(arr_rc[:, 1], fit_b)
        # Standardize residuals; PIT through Phi.
        h_for_resid_a = h_traj_a[:-1]
        h_for_resid_b = h_traj_b[:-1]
        z_a = arr_r[:, 0] / np.sqrt(h_for_resid_a)
        z_b = arr_r[:, 1] / np.sqrt(h_for_resid_b)
        u = clamp_pit(norm.cdf(z_a))
        v = clamp_pit(norm.cdf(z_b))
        h_next_a = float(h_traj_a[-1])
        h_next_b = float(h_traj_b[-1])

        if self._copula_kind == "gaussian":
            cfit = fit_gaussian_copula_recursion(u, v)
            df: float | None = None
            rho_tilde_last = float(2.0 * np.arctanh(
                np.clip(cfit.rho_trajectory[-1], -1.0 + 1e-8, 1.0 - 1e-8),
            ))
            psi_last = psi_for(self._copula_kind, float(u[-1]), float(v[-1]), df=df)
            # h_{T+1} is already on the trajectory.
            return _FittedPairCopulaHEAVY(
                symbol_a=sym_a, symbol_b=sym_b, n_obs=len(returns),
                copula_kind=self._copula_kind,
                fit_a=fit_a, fit_b=fit_b,
                h_next_a=h_next_a, h_next_b=h_next_b,
                omega_c=cfit.omega, alpha_c=cfit.alpha, beta_c=cfit.beta,
                df=df,
                rho_tilde_last=rho_tilde_last,
                psi_last=psi_last,
                rho_initial=cfit.rho_initial,
                rho_trajectory=cfit.rho_trajectory,
            )

        elif self._copula_kind == "student_t":
            tfit = fit_student_t_copula_recursion(u, v)
            df = tfit.df
            rho_tilde_last = float(2.0 * np.arctanh(
                np.clip(tfit.rho_trajectory[-1], -1.0 + 1e-8, 1.0 - 1e-8),
            ))
            psi_last = psi_for(self._copula_kind, float(u[-1]), float(v[-1]), df=df)
            return _FittedPairCopulaHEAVY(
                symbol_a=sym_a, symbol_b=sym_b, n_obs=len(returns),
                copula_kind=self._copula_kind,
                fit_a=fit_a, fit_b=fit_b,
                h_next_a=h_next_a, h_next_b=h_next_b,
                omega_c=tfit.omega, alpha_c=tfit.alpha, beta_c=tfit.beta,
                df=df,
                rho_tilde_last=rho_tilde_last,
                psi_last=psi_last,
                rho_initial=tfit.rho_initial,
                rho_trajectory=tfit.rho_trajectory,
            )

        elif self._copula_kind in ("clayton", "clayton_180"):
            from eos.analytics.copulas.clayton import fit_clayton_copula_recursion
            from eos.analytics.copulas.clayton_180 import fit_clayton_180_copula_recursion
            if self._copula_kind == "clayton":
                cfit_theta = fit_clayton_copula_recursion(u, v)
            else:
                cfit_theta = fit_clayton_180_copula_recursion(u, v)
            psi_last = psi_for(self._copula_kind, float(u[-1]), float(v[-1]))
            theta_tilde_last = float(np.log(cfit_theta.theta_trajectory[-1]))
            return _FittedPairCopulaHEAVY(
                symbol_a=sym_a, symbol_b=sym_b, n_obs=len(returns),
                copula_kind=self._copula_kind,
                fit_a=fit_a, fit_b=fit_b,
                h_next_a=h_next_a, h_next_b=h_next_b,
                omega_c=cfit_theta.omega, alpha_c=cfit_theta.alpha, beta_c=cfit_theta.beta,
                df=None,
                psi_last=psi_last,
                theta_initial=cfit_theta.theta_initial,
                theta_trajectory=cfit_theta.theta_trajectory,
                theta_tilde_last=theta_tilde_last,
            )

        elif self._copula_kind == "skew_t":
            from eos.analytics.copulas.skew_t import fit_skew_t_copula_recursion
            sfit = fit_skew_t_copula_recursion(u, v)
            df = sfit.df
            rho_tilde_last = float(2.0 * np.arctanh(
                np.clip(sfit.rho_trajectory[-1], -1.0 + 1e-8, 1.0 - 1e-8),
            ))
            psi_last = psi_for(
                self._copula_kind, float(u[-1]), float(v[-1]),
                df=df, alpha_a=sfit.alpha_a, alpha_b=sfit.alpha_b,
            )
            return _FittedPairCopulaHEAVY(
                symbol_a=sym_a, symbol_b=sym_b, n_obs=len(returns),
                copula_kind=self._copula_kind,
                fit_a=fit_a, fit_b=fit_b,
                h_next_a=h_next_a, h_next_b=h_next_b,
                omega_c=sfit.omega, alpha_c=sfit.alpha, beta_c=sfit.beta,
                df=df,
                rho_tilde_last=rho_tilde_last,
                psi_last=psi_last,
                rho_initial=sfit.rho_initial,
                rho_trajectory=sfit.rho_trajectory,
                alpha_a=sfit.alpha_a, alpha_b=sfit.alpha_b,
            )

        elif self._copula_kind == "nmvm":
            assert self._mixing is not None, "nmvm copula requires a mixing distribution"
            pit = np.column_stack([u, v])
            nfit: NMVMStaticFit = fit_nmvm_static(
                pit, mixing=self._mixing, gamma_mode=self._gamma_mode,
            )
            return _FittedPairCopulaHEAVY(
                symbol_a=sym_a, symbol_b=sym_b, n_obs=len(returns),
                copula_kind=self._copula_kind,
                fit_a=fit_a, fit_b=fit_b,
                h_next_a=h_next_a, h_next_b=h_next_b,
                nmvm_mixing=nfit.copula.mixing,
                nmvm_gamma=nfit.copula.gamma,
                nmvm_correlation=nfit.copula.correlation,
                nmvm_gamma_mode=nfit.copula.gamma_mode,
                nmvm_log_likelihood=nfit.log_likelihood,
            )

        else:
            raise ValueError(f"unsupported copula_kind: {self._copula_kind}")

    def forecast_path(
        self,
        fit: _FittedPairCopulaHEAVY,
        observations: pd.DataFrame,
        realized_variance: pd.DataFrame,
    ) -> Iterator[tuple[pd.Timestamp, BivariateDensityForecast]]:
        if list(observations.columns) != [fit.symbol_a, fit.symbol_b]:
            raise ValueError(
                f"observations columns {list(observations.columns)} do not match "
                f"fit symbols ({fit.symbol_a}, {fit.symbol_b})"
            )
        if list(realized_variance.columns) != [fit.symbol_a, fit.symbol_b]:
            raise ValueError(
                "realized_variance columns must match fit symbols"
            )
        if not observations.index.equals(realized_variance.index):
            raise ValueError(
                "observations.index and realized_variance.index must match"
            )
        if observations.empty:
            raise ValueError("observations must be non-empty")
        arr_r = observations.to_numpy(dtype=float)
        arr_rc = realized_variance.to_numpy(dtype=float)
        if not (np.isfinite(arr_r).all() and np.isfinite(arr_rc).all()):
            raise ValueError("observations and realized_variance must be finite")

        h_a, h_b = fit.h_next_a, fit.h_next_b

        # The recursion coefficients are None only for the nmvm kind (which does
        # not use them); every other kind validates them non-None in the fit's
        # __post_init__. Pull them into typed locals so the arithmetic is clean.
        psi_prev: float = fit.psi_last if fit.psi_last is not None else 0.0
        omega_c = fit.omega_c if fit.omega_c is not None else 0.0
        alpha_c = fit.alpha_c if fit.alpha_c is not None else 0.0
        beta_c = fit.beta_c if fit.beta_c is not None else 0.0
        rho_tilde: float = fit.rho_tilde_last if fit.rho_tilde_last is not None else 0.0
        theta_tilde: float = fit.theta_tilde_last if fit.theta_tilde_last is not None else 0.0

        # Build NMVM static copula once before the loop (avoids recreating each step).
        nmvm_copula = None
        if fit.copula_kind == "nmvm":
            assert fit.nmvm_correlation is not None
            assert fit.nmvm_gamma is not None
            assert fit.nmvm_mixing is not None
            assert fit.nmvm_gamma_mode is not None
            nmvm_copula = NMVMCopula(
                correlation=fit.nmvm_correlation,
                gamma=fit.nmvm_gamma,
                mixing=fit.nmvm_mixing,
                gamma_mode=fit.nmvm_gamma_mode,
            )

        copula: BivariateCopula
        for t in range(len(observations)):
            if fit.copula_kind == "nmvm":
                assert nmvm_copula is not None
                copula = nmvm_copula
            elif fit.copula_kind in ("gaussian", "student_t", "skew_t"):
                # Advance rho_tilde using psi from the previous step.
                rho_tilde = omega_c + beta_c * rho_tilde + alpha_c * psi_prev
                rho_t = float(modified_logistic(rho_tilde))
                if fit.copula_kind == "gaussian":
                    copula = build_copula("gaussian", rho=rho_t)
                elif fit.copula_kind == "student_t":
                    copula = build_copula("student_t", rho=rho_t, df=fit.df)
                else:
                    copula = build_copula(
                        "skew_t", rho=rho_t, df=fit.df,
                        alpha_a=fit.alpha_a, alpha_b=fit.alpha_b,
                    )
            else:  # clayton / clayton_180
                theta_tilde = omega_c + beta_c * theta_tilde + alpha_c * psi_prev
                theta_t = float(np.clip(np.exp(theta_tilde), THETA_MIN, THETA_MAX))
                copula = build_copula(fit.copula_kind, theta=theta_t)

            density = BivariateDensityForecast(
                symbol_a=fit.symbol_a, symbol_b=fit.symbol_b,
                mu_a=0.0, mu_b=0.0,
                sigma_a=float(np.sqrt(h_a)), sigma_b=float(np.sqrt(h_b)),
                copula=copula,
            )
            yield observations.index[t], density

            r_a, r_b = float(arr_r[t, 0]), float(arr_r[t, 1])
            rc_a, rc_b = float(arr_rc[t, 0]), float(arr_rc[t, 1])

            # Copula recursion state update — skip for NMVM (static copula).
            # Must use current h_a/h_b (before HEAVY advance) to standardise.
            if fit.copula_kind != "nmvm":
                z_a_t = r_a / float(np.sqrt(h_a))
                z_b_t = r_b / float(np.sqrt(h_b))
                u_t = float(clamp_pit(np.array([norm.cdf(z_a_t)]))[0])
                v_t = float(clamp_pit(np.array([norm.cdf(z_b_t)]))[0])
                if fit.copula_kind == "skew_t":
                    psi_prev = psi_for(
                        fit.copula_kind, u_t, v_t,
                        df=fit.df, alpha_a=fit.alpha_a, alpha_b=fit.alpha_b,
                    )
                elif fit.copula_kind == "student_t":
                    psi_prev = psi_for(fit.copula_kind, u_t, v_t, df=fit.df)
                else:
                    psi_prev = psi_for(fit.copula_kind, u_t, v_t)

            # HEAVY marginal advance — applies to ALL kinds (including NMVM).
            h_a = step_h(
                h_prev=h_a, rc_prev=rc_a,
                alpha=fit.fit_a.alpha, beta=fit.fit_a.beta,
                h_bar=fit.fit_a.h_bar,
            )
            h_b = step_h(
                h_prev=h_b, rc_prev=rc_b,
                alpha=fit.fit_b.alpha, beta=fit.fit_b.beta,
                h_bar=fit.fit_b.h_bar,
            )
