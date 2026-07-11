"""Filter-only one-step-ahead forecaster for DCCGARCH fits.

Holds the fitted GARCH and cDCC parameters fixed and iterates the per-
instrument variance and Q recursions through observed test returns.
"""
from __future__ import annotations

from collections.abc import Iterator

import numpy as np
import pandas as pd

from eos.analytics.estimators._cdcc_recursion import cdcc_step, correlation_from_q
from eos.analytics.estimators.base import FittedCovariance
from eos.analytics.estimators.dcc import _FittedDCC


def _h_to_cov(h: np.ndarray, r: np.ndarray) -> np.ndarray:
    d = np.diag(np.sqrt(h))
    result: np.ndarray = d @ r @ d
    return result


class DCCFilterForecaster:
    """Implements PathForecaster for `_FittedDCC` instances."""

    def forecast_path(
        self, fit: FittedCovariance, observations: pd.DataFrame,
    ) -> Iterator[tuple[pd.Timestamp, pd.DataFrame]]:
        if not isinstance(fit, _FittedDCC):
            raise TypeError(
                f"DCCFilterForecaster requires a _FittedDCC; got {type(fit).__name__}"
            )
        if list(observations.columns) != list(fit.symbols):
            raise ValueError(
                f"observations columns {list(observations.columns)} do not match "
                f"fit symbols {list(fit.symbols)}"
            )
        if observations.empty:
            raise ValueError("observations must be non-empty")
        if not np.isfinite(observations.to_numpy(dtype=float)).all():
            raise ValueError(
                "observations must be finite (no NaN/inf); NaN would silently "
                "propagate through the GARCH and Q recursions"
            )

        params = fit.marginal_params
        alpha, beta = fit.alpha, fit.beta
        q_bar = fit.q_bar

        # Step the GARCH variance once from training-end (T) to T+1 using
        # eps_T = z_T * sqrt(h_T) so the first emitted prediction is H_{T+1}.
        h = np.array([
            p.omega + p.alpha_g * (fit.z_last[j] * np.sqrt(fit.h_last[j])) ** 2
            + p.beta_g * fit.h_last[j]
            for j, p in enumerate(params)
        ])
        q = fit.q_last.copy()

        cols = list(fit.symbols)
        obs_arr = observations.to_numpy(dtype=float)

        for t in range(len(observations)):
            r_pred = correlation_from_q(q)
            cov_pred = _h_to_cov(h, r_pred)
            yield observations.index[t], pd.DataFrame(cov_pred, index=cols, columns=cols)

            # Update state with observation t to prepare for t+1
            r_t = obs_arr[t]
            eps_t = np.array([r_t[j] - p.mu for j, p in enumerate(params)])
            z_t = eps_t / np.sqrt(h)
            # GARCH variance update for t+1
            h = np.array([
                p.omega + p.alpha_g * eps_t[j] ** 2 + p.beta_g * h[j]
                for j, p in enumerate(params)
            ])
            # cDCC Q update for t+1
            q = cdcc_step(q, z_t, q_bar=q_bar, alpha=alpha, beta=beta)
