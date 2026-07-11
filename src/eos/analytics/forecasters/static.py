"""StaticForecaster — predicted cov is just the fitted cov, repeated h times."""
from __future__ import annotations

import pandas as pd

from eos.analytics.estimators.base import FittedCovariance


class StaticForecaster:
    """Adequate for sample/shrinkage estimators where the prediction has no
    time dynamics. DCC's forecaster (Plan B') replaces this with one that
    iterates conditional correlation forward."""

    def forecast(self, fit: FittedCovariance, h: int = 1) -> list[pd.DataFrame]:
        if h < 1:
            raise ValueError(f"h must be >= 1, got {h}")
        return [fit.covariance] * h
