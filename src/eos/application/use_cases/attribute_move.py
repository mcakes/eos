"""Use case: explain a single instrument's move on a given day.

Depends on `MarketDataPort`, never on an adapter. That is what lets this exact
code run against Yahoo at home and the vendor feed at work.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date, timedelta
from typing import cast

import pandas as pd

from eos.analytics.attribution import attribute, training_window
from eos.analytics.factor_models.observed import fit_orthogonaliser, observed_factors
from eos.analytics.returns import log_returns
from eos.domain.factors import Attribution, FactorReturns
from eos.domain.instruments import InstrumentId
from eos.domain.panels import BarField
from eos.domain.timeframe import DateRange, Frequency
from eos.ports.market_data import MarketDataPort


@dataclass(frozen=True)
class AttributeMoveRequest:
    target: InstrumentId
    factors: Mapping[str, InstrumentId]
    as_of: date
    lookback: int = 252
    half_life: int | None = 63
    frequency: Frequency = Frequency.DAILY
    orthogonalisation_order: Sequence[str] | None = field(default=None)
    """Order of precedence when residualising collinear factors. `None` uses the
    insertion order of `factors`, so put the market first."""


class AttributeMove:
    def __init__(self, market_data: MarketDataPort) -> None:
        self._market_data = market_data

    def __call__(self, request: AttributeMoveRequest) -> Attribution:
        if request.target in request.factors.values():
            raise ValueError(f"{request.target} cannot be one of its own factors")

        instruments = [request.target, *request.factors.values()]

        # Pad generously: `lookback` is in *observations*, the window is in
        # calendar days, and holidays and half-days make the ratio unstable.
        # Over-fetching is free once cached; under-fetching fails at fit time.
        window = DateRange(
            start=request.as_of - timedelta(days=int(request.lookback * 1.8) + 30),
            end=request.as_of + timedelta(days=1),
        )
        bars = self._market_data.bars(instruments, window, request.frequency, [BarField.CLOSE])
        prices = bars.field(BarField.CLOSE)

        # Drop rows where any instrument is missing before differencing. A gap in
        # one factor would otherwise become a multi-day return on that factor and
        # a one-day return everywhere else, which silently corrupts every beta.
        complete = prices.frame.dropna(axis=0, how="any")
        if complete.empty:
            raise ValueError("no dates where all instruments have prices")
        returns = log_returns(type(prices)(frame=complete, frequency=request.frequency))

        as_of = pd.Timestamp(request.as_of)
        if as_of not in returns.frame.index:
            raise KeyError(f"{request.as_of} is not a trading day in the fetched data")

        raw_factors = observed_factors(returns, request.factors)
        order = request.orthogonalisation_order or list(request.factors)

        # Fit the basis on the same pre-event window the betas will use, then apply
        # it to the whole sample. Fitting on the full sample would let the event day
        # help define the factors it is about to be measured against.
        index = cast("pd.DatetimeIndex", raw_factors.frame.index)
        train = training_window(index, as_of, request.lookback)
        basis = fit_orthogonaliser(
            FactorReturns(frame=raw_factors.frame.loc[train], frequency=request.frequency), order
        )
        factors = basis.apply(raw_factors)

        return attribute(
            returns.series(request.target),
            factors,
            as_of,
            target_id=request.target,
            lookback=request.lookback,
            half_life=request.half_life,
        )
