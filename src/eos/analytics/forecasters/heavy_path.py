"""PathForecaster wrapping HEAVYForecaster.

Mirrors HARRVPathForecaster shape: emits the cached H-forecast at every
intraday observation row; refreshes at period boundaries by aggregating
the period's intraday returns into a daily return + a realized cov via
the configured cov_estimator, then updating the HEAVY fit.

Coefficients are held fixed at training-end values (filter-only mode);
only the state rolls.
"""
from __future__ import annotations

from collections.abc import Iterator

import pandas as pd

from eos.analytics.estimators.base import CovarianceEstimator, FittedCovariance
from eos.analytics.forecasters.heavy import HEAVYForecaster, _FittedHEAVY


class HEAVYPathForecaster:
    """PathForecaster for `_FittedHEAVY` instances. Emits the H forecast
    (daily-return cov, the natural input for density forecasting)."""

    def __init__(
        self,
        *,
        cov_estimator: CovarianceEstimator,
        period: str = "1D",
    ) -> None:
        self._cov_estimator = cov_estimator
        self._period = period
        self._forecaster = HEAVYForecaster()

    def forecast_path(
        self, fit: FittedCovariance, observations: pd.DataFrame,
    ) -> Iterator[tuple[pd.Timestamp, pd.DataFrame]]:
        if not isinstance(fit, _FittedHEAVY):
            raise TypeError(
                f"HEAVYPathForecaster requires a _FittedHEAVY; "
                f"got {type(fit).__name__}"
            )
        if observations.empty:
            return
        if list(observations.columns) != list(fit.symbols):
            raise ValueError(
                f"observations columns {list(observations.columns)} do not match "
                f"fit symbols {list(fit.symbols)}"
            )

        current_fit: _FittedHEAVY = fit
        current_forecast = self._forecaster.forecast_h(current_fit)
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
                    daily_return = pd.Series(
                        period_returns.sum(axis=0).to_numpy(dtype=float),
                        index=list(current_fit.symbols),
                    )
                    current_fit = self._forecaster.update(
                        current_fit, daily_return, realized_cov,
                    )
                    current_forecast = self._forecaster.forecast_h(current_fit)
                except ValueError:
                    pass
                period_buffer = []
