"""PathForecaster wrapping BottomUpRCForecaster.

Emits the cached index-cov forecast at every observation row; refreshes at
period boundaries by re-fitting the constituent cov on a trailing window
(spanning training history + completed test periods) and re-aggregating to
the index cov via the fit's composition weights.
"""
from __future__ import annotations

from collections.abc import Iterator

import pandas as pd

from eos.analytics.estimators.base import CovarianceEstimator, FittedCovariance
from eos.analytics.forecasters._index_aggregation import aggregate_to_index_cov
from eos.analytics.forecasters.bottom_up_rc import _FittedBottomUpRC
from eos.domain.reference import IndexComposition


class BottomUpRCPathForecaster:
    """PathForecaster for `_FittedBottomUpRC` instances. Yields the current
    K×K index-cov forecast at every intraday tick of the constituent
    observation stream; refits the constituent cov at each period boundary."""

    def __init__(
        self,
        *,
        cov_estimator: CovarianceEstimator,
        composition: IndexComposition,
        period: str = "1D",
        refit_window: int,
    ) -> None:
        if refit_window < 2:
            raise ValueError(
                f"refit_window must be >= 2; got {refit_window}"
            )
        self._cov_estimator = cov_estimator
        self._composition = composition
        self._period = period
        self._refit_window = refit_window

    def forecast_path(
        self, fit: FittedCovariance, observations: pd.DataFrame,
    ) -> Iterator[tuple[pd.Timestamp, pd.DataFrame]]:
        if not isinstance(fit, _FittedBottomUpRC):
            raise TypeError(
                f"BottomUpRCPathForecaster requires a _FittedBottomUpRC; "
                f"got {type(fit).__name__}"
            )
        if observations.empty:
            return
        if list(observations.columns) != list(fit.constituent_symbols):
            raise ValueError(
                f"observations columns {list(observations.columns)} do not "
                f"match fit constituent_symbols {list(fit.constituent_symbols)}"
            )

        current_forecast = fit.covariance
        weights_arr = fit.composition.weights.to_numpy(dtype=float)
        idx_cols = list(fit.index_symbols)

        history = fit.training_constituent_returns
        # Pre-concatenate history + observations so trailing windows are easy
        full = pd.concat([history, observations])
        # Map: position in `observations` → position in `full`
        offset = len(history)

        buckets = pd.Series(observations.index).dt.floor(self._period).to_numpy()

        for k in range(len(observations)):
            yield observations.index[k], current_forecast

            is_last = k == len(observations) - 1
            crosses_boundary = (not is_last) and buckets[k + 1] != buckets[k]
            if crosses_boundary:
                end_pos = offset + k + 1  # exclusive
                start_pos = max(0, end_pos - self._refit_window)
                window = full.iloc[start_pos:end_pos]
                try:
                    new_constituent_fit = self._cov_estimator.fit(window)
                    sigma_n = new_constituent_fit.covariance.to_numpy()
                    sigma_k_arr = aggregate_to_index_cov(sigma_n, weights_arr)
                    current_forecast = pd.DataFrame(
                        sigma_k_arr, index=idx_cols, columns=idx_cols,
                    )
                except ValueError:
                    # Window too small → keep previous forecast
                    pass
