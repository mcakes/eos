"""Per-cell HAR-RV (Corsi 2009) forecaster operating on a series of
covariance matrices.

`HARRVForecaster.fit` runs an independent HAR(3) OLS regression for each
(i, j) cell of the cov-matrix series, storing the coefficients as a
(p, p, 4) array along with the full history (needed to construct the next
forecast's d/w/m features).

`HARRVForecaster.forecast` evaluates the per-cell linear combination on
the most recent windows in `cov_history`, symmetrises, and projects to PD
via the existing `pd_floor` helper (logged warning when projection fires).

`HARRVForecaster.update` appends a freshly observed cov to the history
without changing the coefficients (filter-only mode).
"""
from __future__ import annotations

import logging
from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np
import pandas as pd

from eos.analytics.estimators._cdcc_recursion import pd_floor
from eos.analytics.forecasters._har_regression import (
    build_har_features,
    fit_har_ols,
)

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class _FittedHARRV:
    coefficients: np.ndarray         # (p, p, 4) — per-cell [β_0, β_d, β_w, β_m]
    cov_history: np.ndarray          # (n_obs, p, p)
    symbols: tuple[str, ...]
    window_d: int
    window_w: int
    window_m: int


class HARRVForecaster:
    """Per-cell HAR(3) forecaster on a series of cov matrices."""

    def __init__(
        self,
        *,
        window_d: int = 1,
        window_w: int = 5,
        window_m: int = 22,
    ) -> None:
        if window_d != 1:
            raise ValueError(
                "HAR-d component is always a single lag; window_d must be 1. "
                "The parameter is kept in the API for future symmetry but the "
                "OLS features and forecast both use rv[t] directly."
            )
        if window_w < 1 or window_m < 1:
            raise ValueError("HAR windows must all be >= 1")
        self._window_d = window_d
        self._window_w = window_w
        self._window_m = window_m

    def fit(
        self,
        cov_series: Iterable[tuple[pd.Timestamp, pd.DataFrame]],
    ) -> _FittedHARRV:
        materialised = list(cov_series)

        # Validate shapes and finite values before checking length, so that
        # inconsistent-shape errors surface even on short series.
        if not materialised:
            raise ValueError("cov series is empty")
        first_cov = materialised[0][1]
        symbols = tuple(str(c) for c in first_cov.columns)
        p = len(symbols)

        history = np.empty((len(materialised), p, p), dtype=float)
        for k, (_ts, cov_df) in enumerate(materialised):
            if cov_df.shape != (p, p) or list(cov_df.columns) != list(symbols):
                raise ValueError(
                    f"cov at index {k} has inconsistent shape/columns; "
                    f"expected {p}x{p} with {list(symbols)}"
                )
            arr = cov_df.to_numpy(dtype=float)
            if not np.isfinite(arr).all():
                raise ValueError(
                    f"cov at index {k} contains non-finite values"
                )
            history[k] = arr

        if len(materialised) < self._window_m + 2:
            raise ValueError(
                f"cov series too short for window_m={self._window_m}; "
                f"need >= {self._window_m + 2}, got {len(materialised)}"
            )

        coefficients = np.zeros((p, p, 4))
        for i in range(p):
            for j in range(i, p):
                cell_series = history[:, i, j]
                features, targets = build_har_features(
                    cell_series,
                    window_d=self._window_d,
                    window_w=self._window_w,
                    window_m=self._window_m,
                )
                coefficients[i, j] = fit_har_ols(features, targets)
                if i != j:
                    coefficients[j, i] = coefficients[i, j]

        return _FittedHARRV(
            coefficients=coefficients,
            cov_history=history,
            symbols=symbols,
            window_d=self._window_d,
            window_w=self._window_w,
            window_m=self._window_m,
        )

    def forecast(self, fit: _FittedHARRV) -> pd.DataFrame:
        history = fit.cov_history
        n = history.shape[0]
        if n < fit.window_m:
            raise ValueError(
                f"cov_history too short for window_m={fit.window_m}; "
                f"got n={n}"
            )
        # window_d is always 1 (asserted at construction); use history[-1]
        # directly so the forecast feature exactly mirrors the OLS-train feature.
        last_d = history[-1]
        last_w = history[-fit.window_w :].mean(axis=0)
        last_m = history[-fit.window_m :].mean(axis=0)

        p = history.shape[1]
        forecast_arr = np.zeros((p, p))
        for i in range(p):
            for j in range(i, p):
                beta = fit.coefficients[i, j]
                pred = (
                    beta[0]
                    + beta[1] * last_d[i, j]
                    + beta[2] * last_w[i, j]
                    + beta[3] * last_m[i, j]
                )
                forecast_arr[i, j] = pred
                if i != j:
                    forecast_arr[j, i] = pred

        floored = pd_floor(forecast_arr, eps=1e-10)
        if not np.allclose(floored, forecast_arr):
            log.warning("har_rv.forecast.pd_floored")
        return pd.DataFrame(
            floored, index=list(fit.symbols), columns=list(fit.symbols),
        )

    def update(
        self, fit: _FittedHARRV, new_cov: pd.DataFrame,
    ) -> _FittedHARRV:
        p = fit.cov_history.shape[1]
        if new_cov.shape != (p, p) or list(new_cov.columns) != list(fit.symbols):
            raise ValueError(
                f"new_cov has inconsistent shape/columns; expected "
                f"{p}x{p} with {list(fit.symbols)}"
            )
        new_arr = new_cov.to_numpy(dtype=float)
        if not np.isfinite(new_arr).all():
            raise ValueError("new_cov contains non-finite values")
        new_history = np.concatenate([fit.cov_history, new_arr[None, :, :]], axis=0)
        return _FittedHARRV(
            coefficients=fit.coefficients,
            cov_history=new_history,
            symbols=fit.symbols,
            window_d=fit.window_d,
            window_w=fit.window_w,
            window_m=fit.window_m,
        )
