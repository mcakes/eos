"""Pair-copula forecaster with GARCH(1,1) marginals.

Two-stage IFM fit on training returns:
1. fit_univariate_garch on each leg
2. PIT standardized residuals through Phi
3. fit_*_copula_recursion on (u, v), dispatching on copula_kind

Filter through test observations holds all params fixed; emits one
BivariateDensityForecast per timestamp.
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
from eos.analytics.estimators._garch_marginals import GARCHParams
from eos.analytics.estimators.base import as_frame
from eos.analytics.forecasters._garch_univariate import (
    fit_univariate_garch,
    step_variance,
)
from eos.domain.panels import ReturnPanel


@dataclass(frozen=True)
class _FittedPairCopulaGARCH:
    symbol_a: Hashable
    symbol_b: Hashable
    n_obs: int
    copula_kind: CopulaKind

    # Marginal params per leg
    params_a: GARCHParams
    params_b: GARCHParams

    # Filter state at training end (h_T+1 already stepped one ahead)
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


class PairCopulaGARCHForecaster:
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

    def fit(self, returns: ReturnPanel | pd.DataFrame) -> _FittedPairCopulaGARCH:
        returns = as_frame(returns)
        if returns.shape[1] != 2:
            raise ValueError(
                f"returns must have exactly 2 columns; got {returns.shape[1]}"
            )
        arr = returns.to_numpy(dtype=float)
        if not np.isfinite(arr).all():
            raise ValueError("returns must be finite (no NaN/inf)")
        # Preserve the original column labels for identity; the GARCH marginal
        # plumbing wants the plain symbol name for its per-leg keys.
        label_a, label_b = returns.columns[0], returns.columns[1]
        fit_a = fit_univariate_garch(returns.iloc[:, 0], symbol=str(label_a))
        fit_b = fit_univariate_garch(returns.iloc[:, 1], symbol=str(label_b))
        # Standardized residuals -> PIT through Phi.
        z_a = fit_a.std_residuals
        z_b = fit_b.std_residuals
        u = clamp_pit(norm.cdf(z_a))
        v = clamp_pit(norm.cdf(z_b))

        # Compute h_{T+1} for each leg (one GARCH step beyond training end).
        eps_last_a = float(z_a[-1] * np.sqrt(fit_a.conditional_variance[-1]))
        eps_last_b = float(z_b[-1] * np.sqrt(fit_b.conditional_variance[-1]))
        h_next_a = step_variance(
            h_prev=float(fit_a.conditional_variance[-1]), eps_prev=eps_last_a,
            omega=fit_a.params.omega, alpha=fit_a.params.alpha_g,
            beta=fit_a.params.beta_g,
        )
        h_next_b = step_variance(
            h_prev=float(fit_b.conditional_variance[-1]), eps_prev=eps_last_b,
            omega=fit_b.params.omega, alpha=fit_b.params.alpha_g,
            beta=fit_b.params.beta_g,
        )

        if self._copula_kind == "gaussian":
            cfit = fit_gaussian_copula_recursion(u, v)
            df: float | None = None
            rho_tilde_last = float(2.0 * np.arctanh(
                np.clip(cfit.rho_trajectory[-1], -1.0 + 1e-8, 1.0 - 1e-8),
            ))
            psi_last = psi_for(self._copula_kind, float(u[-1]), float(v[-1]), df=df)
            return _FittedPairCopulaGARCH(
                symbol_a=label_a, symbol_b=label_b, n_obs=len(returns),
                copula_kind=self._copula_kind,
                params_a=fit_a.params, params_b=fit_b.params,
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
            return _FittedPairCopulaGARCH(
                symbol_a=label_a, symbol_b=label_b, n_obs=len(returns),
                copula_kind=self._copula_kind,
                params_a=fit_a.params, params_b=fit_b.params,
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
            return _FittedPairCopulaGARCH(
                symbol_a=label_a, symbol_b=label_b, n_obs=len(returns),
                copula_kind=self._copula_kind,
                params_a=fit_a.params, params_b=fit_b.params,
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
            return _FittedPairCopulaGARCH(
                symbol_a=label_a, symbol_b=label_b, n_obs=len(returns),
                copula_kind=self._copula_kind,
                params_a=fit_a.params, params_b=fit_b.params,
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
            return _FittedPairCopulaGARCH(
                symbol_a=label_a, symbol_b=label_b, n_obs=len(returns),
                copula_kind=self._copula_kind,
                params_a=fit_a.params, params_b=fit_b.params,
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
        fit: _FittedPairCopulaGARCH,
        observations: pd.DataFrame,
    ) -> Iterator[tuple[pd.Timestamp, BivariateDensityForecast]]:
        if list(observations.columns) != [fit.symbol_a, fit.symbol_b]:
            raise ValueError(
                f"observations columns {list(observations.columns)} do not match "
                f"fit symbols ({fit.symbol_a}, {fit.symbol_b})"
            )
        if observations.empty:
            raise ValueError("observations must be non-empty")
        arr = observations.to_numpy(dtype=float)
        if not np.isfinite(arr).all():
            raise ValueError("observations must be finite (no NaN/inf)")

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
                mu_a=fit.params_a.mu, mu_b=fit.params_b.mu,
                sigma_a=float(np.sqrt(h_a)), sigma_b=float(np.sqrt(h_b)),
                copula=copula,
            )
            yield observations.index[t], density

            # Post-emission state update with observation t.
            r_a, r_b = float(arr[t, 0]), float(arr[t, 1])
            eps_a = r_a - fit.params_a.mu
            eps_b = r_b - fit.params_b.mu

            # Copula recursion state update — skip for NMVM (static copula).
            # Must use current h_a/h_b (before GARCH advance) to standardise.
            if fit.copula_kind != "nmvm":
                z_a_t = eps_a / float(np.sqrt(h_a))
                z_b_t = eps_b / float(np.sqrt(h_b))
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

            # GARCH marginal advance — applies to ALL kinds (including NMVM).
            h_a = step_variance(
                h_prev=h_a, eps_prev=eps_a,
                omega=fit.params_a.omega, alpha=fit.params_a.alpha_g,
                beta=fit.params_a.beta_g,
            )
            h_b = step_variance(
                h_prev=h_b, eps_prev=eps_b,
                omega=fit.params_b.omega, alpha=fit.params_b.alpha_g,
                beta=fit.params_b.beta_g,
            )
