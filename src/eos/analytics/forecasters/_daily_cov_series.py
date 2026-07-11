"""Helper: aggregate intraday returns into a series of per-period realized
covariance matrices using a configurable estimator."""
from __future__ import annotations

from collections.abc import Iterator
from typing import cast

import pandas as pd

from eos.analytics.estimators.base import CovarianceEstimator


def daily_realized_cov_series(
    intraday_returns: pd.DataFrame,
    *,
    estimator: CovarianceEstimator,
    period: str = "1D",
) -> Iterator[tuple[pd.Timestamp, pd.DataFrame]]:
    """Group `intraday_returns` by `period` (pandas resample offset), apply
    `estimator.fit(group_returns).covariance` per group, yield
    `(period_floor_ts, cov)` pairs.

    Groups too small for the estimator (e.g., a single observation when the
    estimator requires at least 2) are skipped silently — half-day sessions
    or session-edge periods don't break the iteration.
    """
    index = intraday_returns.index
    if len(intraday_returns) > 0 and not (
        isinstance(index, pd.DatetimeIndex) and index.tz is not None
    ):
        raise ValueError("intraday_returns index must be tz-aware")
    if intraday_returns.empty:
        return

    grouper = pd.Grouper(level=0, freq=period)
    for period_ts, group in intraday_returns.groupby(grouper):
        if len(group) < 2:
            continue
        try:
            fit = estimator.fit(group)
        except ValueError:
            continue
        yield cast("pd.Timestamp", period_ts), fit.covariance
