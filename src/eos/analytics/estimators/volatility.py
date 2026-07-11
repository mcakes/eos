"""Conditional volatility, and standardising returns by it.

Most of what gets called non-stationarity in a return panel is volatility moving,
not the correlation structure moving. Dividing each column by its own conditional
volatility gets you much closer to the i.i.d. draws that every downstream
estimator silently assumes — and it is cheaper and more reliable than any of the
sophisticated machinery you would otherwise reach for.

What this buys, precisely:

* Marchenko-Pastur, parallel analysis and the Tracy-Widom edge all assume
  identically distributed rows. Heteroskedastic rows fatten the eigenvalue bulk,
  and the counting tests over-report factors.
* A pooled correlation estimate over a heteroskedastic sample is a
  *volatility-weighted* average of the sub-period correlations, not an
  equal-weighted one. Two hundred crisis days can dominate four years of data.
  Standardising equalises each observation's influence.
* Eigenvector stability across windows improves, for the same reason.

What this does *not* buy, contrary to a natural but wrong intuition: it cannot
change the correlation measured *within* a constant-volatility window. Correlation
is invariant to scaling each series by a constant, and within such a window that
is all the division does. So this does not address the Forbes & Rigobon (2002)
observation that correlations estimated on high-volatility subsamples are biased
upward relative to the unconditional correlation — that bias comes from
conditioning on the factor's variance, and undoing it requires conditioning on
the factor, not on each series' own volatility.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from eos.domain.panels import ReturnKind, ReturnPanel


def ewma_volatility(
    returns: ReturnPanel, *, half_life: int = 63, min_periods: int | None = None
) -> pd.DataFrame:
    """Volatility forecast for period `t`, using observations strictly before `t`.

    The `.shift(1)` is the whole point. `ewm(...).mean()` at `t` includes `r_t`,
    so standardising by it would divide each return by a quantity that knows it —
    shrinking exactly the outliers you care about and manufacturing a panel that
    looks beautifully well-behaved and is a lie.

    Uses `E[r^2]` rather than variance about a rolling mean: at daily frequency
    the mean is indistinguishable from zero and estimating it only adds noise.
    """
    if half_life <= 0:
        raise ValueError("half_life must be positive")
    periods = min_periods if min_periods is not None else half_life

    mean_square = (
        returns.frame.pow(2)
        .ewm(halflife=half_life, adjust=False, min_periods=periods)
        .mean()
        .shift(1)
    )
    return mean_square.pow(0.5)


def devolatise(
    returns: ReturnPanel, *, half_life: int = 63, min_periods: int | None = None
) -> tuple[ReturnPanel, pd.DataFrame]:
    """Standardise each column by its own one-step-ahead conditional volatility.

    Returns the standardised panel and the volatilities used, because the
    volatilities are needed to map any result back into return space.

    The output is `ReturnKind.STANDARDISED`: it is additive over neither time nor
    instruments, and summing it means nothing.
    """
    volatility = ewma_volatility(returns, half_life=half_life, min_periods=min_periods)
    standardised = returns.frame / volatility.replace(0.0, np.nan)

    usable = standardised.dropna(axis=0, how="all")
    return (
        ReturnPanel(frame=usable, frequency=returns.frequency, kind=ReturnKind.STANDARDISED),
        volatility.loc[usable.index],
    )
