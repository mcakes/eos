"""PathForecaster wrapping HARRVForecaster.

Accumulates intraday observations into the current period's buffer; emits
the current cached daily forecast at every observation row; rolls the
period and updates the HAR fit when the period boundary is crossed.

Coefficients are held fixed at training-end values (filter-only mode).
Same shape as DCCFilterForecaster's filter approach but on a daily-cov
time grid rather than per-observation.
"""
from __future__ import annotations

from collections.abc import Iterator

import pandas as pd

from eos.analytics.estimators.base import CovarianceEstimator, FittedCovariance
from eos.analytics.forecasters.har_rv import HARRVForecaster, _FittedHARRV


class HARRVPathForecaster:
    """PathForecaster for `_FittedHARRV` instances."""

    def __init__(
        self,
        *,
        cov_estimator: CovarianceEstimator,
        period: str = "1D",
        window_d: int = 1,
        window_w: int = 5,
        window_m: int = 22,
    ) -> None:
        self._cov_estimator = cov_estimator
        self._period = period
        self._forecaster = HARRVForecaster(
            window_d=window_d, window_w=window_w, window_m=window_m,
        )

    def forecast_path(
        self, fit: FittedCovariance, observations: pd.DataFrame,
    ) -> Iterator[tuple[pd.Timestamp, pd.DataFrame]]:
        if not isinstance(fit, _FittedHARRV):
            raise TypeError(
                f"HARRVPathForecaster requires a _FittedHARRV; "
                f"got {type(fit).__name__}"
            )
        if observations.empty:
            return
        if list(observations.columns) != list(fit.symbols):
            raise ValueError(
                f"observations columns {list(observations.columns)} do not match "
                f"fit symbols {list(fit.symbols)}"
            )

        current_fit: _FittedHARRV = fit
        current_forecast = self._forecaster.forecast(current_fit)
        buckets = pd.Series(observations.index).dt.floor(self._period).to_numpy()

        period_buffer: list[int] = []
        for k in range(len(observations)):
            yield observations.index[k], current_forecast
            period_buffer.append(k)

            is_last = k == len(observations) - 1
            crosses_boundary = (not is_last) and buckets[k + 1] != buckets[k]
            if crosses_boundary:
                period_returns = observations.iloc[period_buffer]
                try:
                    realized_cov = (
                        self._cov_estimator.fit(period_returns).covariance
                    )
                    current_fit = self._forecaster.update(current_fit, realized_cov)
                    current_forecast = self._forecaster.forecast(current_fit)
                except ValueError:
                    pass
                period_buffer = []
