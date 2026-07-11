"""Rolling realized covariance — used for evaluation, not as an Estimator."""
from __future__ import annotations

from collections.abc import Iterator

import numpy as np
import pandas as pd

from eos.analytics.estimators.base import as_frame
from eos.domain.panels import ReturnPanel


def rolling_realized_covariance(
    returns: ReturnPanel | pd.DataFrame, *, window: int, min_periods: int | None = None,
) -> Iterator[tuple[pd.Timestamp, pd.DataFrame]]:
    """Yield (timestamp, covariance) for each rolling window.

    The yielded `timestamp` is the right edge of the window. By default the
    first yielded pair corresponds to the (window-1)th index (full window);
    set `min_periods` lower to also yield partial windows from earlier indices.
    """
    returns = as_frame(returns)
    if window < 2:
        raise ValueError(f"window must be >= 2, got {window}")
    n_min = min_periods if min_periods is not None else window
    if not 2 <= n_min <= window:
        raise ValueError(
            f"min_periods must be in [2, window]; got min_periods={min_periods}, "
            f"window={window}"
        )
    cols = list(returns.columns)
    arr = returns.to_numpy(dtype=float)
    for i in range(n_min - 1, len(returns)):
        start = max(0, i - window + 1)
        slice_ = arr[start : i + 1]
        cov = np.cov(slice_, rowvar=False)
        yield returns.index[i], pd.DataFrame(cov, index=cols, columns=cols)
