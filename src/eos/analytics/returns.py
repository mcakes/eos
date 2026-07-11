"""Price -> return transforms."""

from __future__ import annotations

import numpy as np
import pandas as pd

from eos.domain.panels import PricePanel, ReturnKind, ReturnPanel


def log_returns(prices: PricePanel) -> ReturnPanel:
    """Log returns are additive over time, which is why attribution uses them:
    a decomposition of a multi-period move is just the sum of the single-period ones."""
    frame = prices.frame.apply(np.log).diff().iloc[1:]
    return ReturnPanel(frame=frame, frequency=prices.frequency, kind=ReturnKind.LOG)


def simple_returns(prices: PricePanel) -> ReturnPanel:
    """Simple returns are additive across instruments — use these, not log returns,
    when aggregating names into a portfolio or index."""
    frame = prices.frame.pct_change().iloc[1:]
    return ReturnPanel(frame=frame, frequency=prices.frequency, kind=ReturnKind.SIMPLE)


def exponential_weights(n: int, half_life: int | None) -> np.ndarray:
    """Weights over `n` observations, oldest first, summing to 1.

    `half_life=None` gives equal weights. Otherwise the observation `half_life`
    periods before the most recent one gets half its weight.
    """
    if n <= 0:
        raise ValueError("n must be positive")
    if half_life is None:
        return np.full(n, 1.0 / n)
    if half_life <= 0:
        raise ValueError("half_life must be positive")
    age = np.arange(n - 1, -1, -1, dtype=float)
    w = 0.5 ** (age / half_life)
    return w / w.sum()


def annualised_vol(returns: pd.Series, half_life: int | None = None) -> float:
    r = returns.dropna().to_numpy()
    if r.size < 2:
        return float("nan")
    w = exponential_weights(r.size, half_life)
    mean = float(w @ r)
    var = float(w @ (r - mean) ** 2)
    return float(np.sqrt(var))
