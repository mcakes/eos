"""FRED adapter for macro series — the free source for the "driving factors" side.

FRED gives levels, not bars, and many series are *restated*: today's print of
GDP is not what was printed a year ago. `point_in_time=False` marks that. When
this matters (it does, for any analysis of how markets reacted to a release),
the ALFRED vintage API is the honest answer and belongs in a separate adapter.
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import date

import pandas as pd
from pandas_datareader import data as pdr

from eos.domain.instruments import AssetClass
from eos.domain.panels import BarField, BarPanel
from eos.domain.timeframe import DateRange, Frequency
from eos.ports.market_data import Capabilities, MarketDataError

CAPABILITIES = Capabilities(
    frequencies=frozenset({Frequency.DAILY, Frequency.WEEKLY, Frequency.MONTHLY}),
    asset_classes=frozenset({AssetClass.MACRO, AssetClass.RATE}),
    fields=frozenset({BarField.CLOSE}),
    earliest=date(1947, 1, 1),
    point_in_time=False,
)


class FredMarketData:
    """Implements `MarketDataPort`. The canonical symbol *is* the FRED series id."""

    @property
    def capabilities(self) -> Capabilities:
        return CAPABILITIES

    def bars(
        self,
        instruments: Sequence[str],
        window: DateRange,
        frequency: Frequency,
        fields: Sequence[BarField] = (BarField.CLOSE,),
    ) -> BarPanel:
        CAPABILITIES.check(frequency, window)
        if set(fields) != {BarField.CLOSE}:
            raise MarketDataError("FRED serves levels only; request CLOSE")

        series_ids = list(instruments)
        raw = pdr.DataReader(series_ids, "fred", window.start, window.end)
        if raw.empty:
            raise MarketDataError(f"FRED returned nothing for {series_ids}")

        # FRED reports on the series' native calendar; forward-fill so a monthly
        # macro series can sit alongside daily prices without punching holes in
        # every regression that touches it.
        raw = raw.ffill()

        # The canonical symbol *is* the FRED series id, so the returned columns are
        # already the symbols; just attach the (symbol, field) level.
        raw.columns = pd.MultiIndex.from_tuples([(c, BarField.CLOSE) for c in raw.columns])
        raw.index = pd.DatetimeIndex(raw.index)
        return BarPanel(frame=raw, frequency=frequency)
