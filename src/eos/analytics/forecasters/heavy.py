"""Scalar HEAVY-RR forecaster (Noureldin-Shephard-Sheppard 2012).

Two-step QMLE: M equation first (Wishart-style on RC series), then H
equation (Gaussian on daily returns under H_t). Covariance targeting
sets H_bar = M_bar = sample mean of RC over training. Coefficients
held fixed at training-end values; only the state rolls in `update()`.
"""
from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np
import pandas as pd

from eos.analytics.estimators.sample import correlation_from_cov
from eos.analytics.forecasters._heavy_optimizer import (
    fit_h_equation,
    fit_m_equation,
)
from eos.analytics.forecasters._heavy_recursion import (
    covariance_target,
    heavy_step,
    iterate_heavy_state,
)

# Minimum observations for stable estimation. Defaults are forgiving for
# research / synthetic-test use; production scripts can pass a higher
# constructor value if desired (see __init__).
_DEFAULT_MIN_OBS = 10


@dataclass(frozen=True)
class _FittedHEAVY:
    # FittedCovariance Protocol surface (H_last is the daily-return cov).
    covariance: pd.DataFrame
    correlation: pd.DataFrame
    n_obs: int

    # H equation
    alpha_h: float
    beta_h: float
    log_likelihood_h: float
    h_bar: np.ndarray
    h_last: np.ndarray

    # M equation
    alpha_m: float
    beta_m: float
    log_likelihood_m: float
    m_bar: np.ndarray
    m_last: np.ndarray

    # State for forward iteration
    rc_history: np.ndarray
    daily_returns_history: np.ndarray

    symbols: tuple[str, ...]


class HEAVYForecaster:
    """Scalar HEAVY-RR forecaster with covariance targeting."""

    def __init__(
        self,
        *,
        min_observations: int = _DEFAULT_MIN_OBS,
        max_iter: int = 200,
        tol: float = 1e-7,
    ) -> None:
        self._min_observations = min_observations
        self._max_iter = max_iter
        self._tol = tol

    def fit(
        self,
        daily_returns: pd.DataFrame,
        rc_series: Iterable[tuple[pd.Timestamp, pd.DataFrame]],
    ) -> _FittedHEAVY:
        rc_list = list(rc_series)
        if len(daily_returns) != len(rc_list):
            raise ValueError(
                f"daily_returns length ({len(daily_returns)}) must equal "
                f"rc_series length ({len(rc_list)})"
            )
        if len(daily_returns) < self._min_observations:
            raise ValueError(
                f"too short for stable estimation; need >= "
                f"{self._min_observations} observations, got {len(daily_returns)}"
            )

        symbols = tuple(str(c) for c in daily_returns.columns)
        p = len(symbols)
        n = len(daily_returns)

        rc_array = np.empty((n, p, p), dtype=float)
        for k, (_ts, rc_df) in enumerate(rc_list):
            if rc_df.shape != (p, p) or list(rc_df.columns) != list(symbols):
                raise ValueError(
                    f"rc at index {k} has inconsistent shape/columns; expected "
                    f"{p}x{p} with {list(symbols)}"
                )
            rc_array[k] = rc_df.to_numpy(dtype=float)

        returns_array = daily_returns.to_numpy(dtype=float)
        if not np.isfinite(returns_array).all():
            raise ValueError("daily_returns must be finite (no NaN/inf)")
        if not np.isfinite(rc_array).all():
            raise ValueError("rc_series must contain only finite values")

        target = covariance_target(rc_array)
        h_bar = target
        m_bar = target

        alpha_m, beta_m, ll_m = fit_m_equation(
            rc_array, m_bar=m_bar, max_iter=self._max_iter, tol=self._tol,
        )
        alpha_h, beta_h, ll_h = fit_h_equation(
            returns_array, rc_array, h_bar=h_bar,
            max_iter=self._max_iter, tol=self._tol,
        )

        h_traj = iterate_heavy_state(
            rc_array, target=h_bar, alpha=alpha_h, beta=beta_h,
        )
        m_traj = iterate_heavy_state(
            rc_array, target=m_bar, alpha=alpha_m, beta=beta_m,
        )
        h_last = h_traj[-1]
        m_last = m_traj[-1]

        cov_df = pd.DataFrame(h_last, index=list(symbols), columns=list(symbols))
        corr_df = pd.DataFrame(
            correlation_from_cov(h_last),
            index=list(symbols), columns=list(symbols),
        )

        return _FittedHEAVY(
            covariance=cov_df,
            correlation=corr_df,
            n_obs=n,
            alpha_h=alpha_h, beta_h=beta_h, log_likelihood_h=ll_h,
            h_bar=h_bar, h_last=h_last,
            alpha_m=alpha_m, beta_m=beta_m, log_likelihood_m=ll_m,
            m_bar=m_bar, m_last=m_last,
            rc_history=rc_array,
            daily_returns_history=returns_array,
            symbols=symbols,
        )

    def forecast_h(self, fit: _FittedHEAVY) -> pd.DataFrame:
        """Next-period H (daily-return cov)."""
        next_h = heavy_step(
            fit.h_last, fit.rc_history[-1],
            target=fit.h_bar, alpha=fit.alpha_h, beta=fit.beta_h,
        )
        return pd.DataFrame(
            next_h, index=list(fit.symbols), columns=list(fit.symbols),
        )

    def forecast_m(self, fit: _FittedHEAVY) -> pd.DataFrame:
        """Next-period M (realized-measure expectation)."""
        next_m = heavy_step(
            fit.m_last, fit.rc_history[-1],
            target=fit.m_bar, alpha=fit.alpha_m, beta=fit.beta_m,
        )
        return pd.DataFrame(
            next_m, index=list(fit.symbols), columns=list(fit.symbols),
        )

    def update(
        self,
        fit: _FittedHEAVY,
        new_daily_return: pd.Series,
        new_rc: pd.DataFrame,
    ) -> _FittedHEAVY:
        """Append the just-observed daily return + realized cov; roll H and M
        one step forward using the fixed coefficients (filter-only mode)."""
        p = fit.h_last.shape[0]
        if list(new_daily_return.index) != list(fit.symbols):
            raise ValueError(
                f"new_daily_return index {list(new_daily_return.index)} does "
                f"not match fit symbols {list(fit.symbols)}"
            )
        if new_rc.shape != (p, p) or list(new_rc.columns) != list(fit.symbols):
            raise ValueError(
                f"new_rc has inconsistent shape/columns; expected {p}x{p} "
                f"with {list(fit.symbols)}"
            )
        new_ret_arr = new_daily_return.to_numpy(dtype=float)
        new_rc_arr = new_rc.to_numpy(dtype=float)
        if not np.isfinite(new_ret_arr).all() or not np.isfinite(new_rc_arr).all():
            raise ValueError("new_daily_return and new_rc must be finite")

        new_h = heavy_step(
            fit.h_last, new_rc_arr,
            target=fit.h_bar, alpha=fit.alpha_h, beta=fit.beta_h,
        )
        new_m = heavy_step(
            fit.m_last, new_rc_arr,
            target=fit.m_bar, alpha=fit.alpha_m, beta=fit.beta_m,
        )
        new_rc_history = np.concatenate(
            [fit.rc_history, new_rc_arr[None, :, :]], axis=0,
        )
        new_returns_history = np.concatenate(
            [fit.daily_returns_history, new_ret_arr[None, :]], axis=0,
        )
        cov_df = pd.DataFrame(
            new_h, index=list(fit.symbols), columns=list(fit.symbols),
        )
        corr_df = pd.DataFrame(
            correlation_from_cov(new_h),
            index=list(fit.symbols), columns=list(fit.symbols),
        )
        return _FittedHEAVY(
            covariance=cov_df,
            correlation=corr_df,
            n_obs=fit.n_obs + 1,
            alpha_h=fit.alpha_h, beta_h=fit.beta_h,
            log_likelihood_h=fit.log_likelihood_h,
            h_bar=fit.h_bar, h_last=new_h,
            alpha_m=fit.alpha_m, beta_m=fit.beta_m,
            log_likelihood_m=fit.log_likelihood_m,
            m_bar=fit.m_bar, m_last=new_m,
            rc_history=new_rc_history,
            daily_returns_history=new_returns_history,
            symbols=fit.symbols,
        )
