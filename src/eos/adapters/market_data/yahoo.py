"""Yahoo Finance adapter — the free/home data source.

Honest about what it is: no point-in-time reference data, adjusted prices get
restated after corporate actions, and intraday history is capped at a month.
Those constraints live in `capabilities` so that a use case which needs more
fails at the boundary instead of quietly computing something wrong.
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import date

import pandas as pd
import yfinance as yf

from eos.adapters.symbology import YahooSymbology
from eos.domain.instruments import AssetClass, InstrumentId
from eos.domain.panels import BarField, BarPanel
from eos.domain.timeframe import DateRange, Frequency
from eos.ports.market_data import Capabilities, MarketDataError

_INTERVALS: dict[Frequency, str] = {
    Frequency.MINUTE_1: "1m",
    Frequency.MINUTE_5: "5m",
    Frequency.MINUTE_30: "30m",
    Frequency.HOUR_1: "1h",
    Frequency.DAILY: "1d",
    Frequency.WEEKLY: "1wk",
    Frequency.MONTHLY: "1mo",
}

_FIELDS: dict[str, BarField] = {
    "Open": BarField.OPEN,
    "High": BarField.HIGH,
    "Low": BarField.LOW,
    "Close": BarField.CLOSE,
    "Volume": BarField.VOLUME,
}

CAPABILITIES = Capabilities(
    frequencies=frozenset(_INTERVALS),
    asset_classes=frozenset(AssetClass) - {AssetClass.MACRO, AssetClass.CREDIT},
    fields=frozenset(_FIELDS.values()),
    earliest=date(1962, 1, 2),
    max_lookback_days={
        Frequency.MINUTE_1: 30,
        Frequency.MINUTE_5: 60,
        Frequency.MINUTE_30: 60,
        Frequency.HOUR_1: 730,
    },
    point_in_time=False,
)


class YahooMarketData:
    """Implements `MarketDataPort`."""

    def __init__(self, symbology: YahooSymbology | None = None) -> None:
        self._symbology = symbology or YahooSymbology()

    @property
    def capabilities(self) -> Capabilities:
        return CAPABILITIES

    def bars(
        self,
        instruments: Sequence[InstrumentId],
        window: DateRange,
        frequency: Frequency,
        fields: Sequence[BarField] = (BarField.CLOSE,),
    ) -> BarPanel:
        CAPABILITIES.check(instruments, frequency, window)
        unknown = set(fields) - CAPABILITIES.fields
        if unknown:
            raise MarketDataError(f"Yahoo does not serve fields {sorted(unknown)}")

        tickers = {self._symbology.to_vendor(i): i for i in instruments}
        raw = yf.download(
            list(tickers),
            start=window.start,
            end=window.end,
            interval=_INTERVALS[frequency],
            auto_adjust=True,
            progress=False,
            group_by="ticker",
            # yfinance's timezone cache is a SQLite file with no cross-thread
            # locking; concurrent downloads deadlock it ("database is locked").
            # We have our own cache, so the parallelism buys nothing anyway.
            threads=False,
        )
        if raw is None or raw.empty:
            raise MarketDataError(f"Yahoo returned nothing for {sorted(tickers)} over {window}")

        # yfinance drops the ticker level when exactly one symbol is requested.
        if not isinstance(raw.columns, pd.MultiIndex):
            raw.columns = pd.MultiIndex.from_product([list(tickers), raw.columns])

        wanted = set(fields)
        columns: dict[tuple[InstrumentId, BarField], pd.Series] = {}
        for ticker, instrument in tickers.items():
            if ticker not in raw.columns.get_level_values(0):
                raise MarketDataError(f"Yahoo returned no data for {instrument} ({ticker})")
            for vendor_field, field in _FIELDS.items():
                if field in wanted and (ticker, vendor_field) in raw.columns:
                    columns[(instrument, field)] = raw[(ticker, vendor_field)]

        # A partial failure — one bad ticker in a batch — comes back as an all-NaN
        # column, not an exception. Left alone it survives until some `dropna` far
        # downstream empties the panel, and the traceback names the wrong thing.
        # Fail here, where we still know which instrument it was.
        empty = sorted({str(i) for (i, _), s in columns.items() if s.isna().all()})
        if empty:
            raise MarketDataError(f"Yahoo returned only NaN for {empty} over {window}")

        frame = pd.DataFrame(columns)
        frame.columns = pd.MultiIndex.from_tuples(list(columns))
        frame.index = pd.DatetimeIndex(frame.index).tz_localize(None)
        return BarPanel(frame=frame.sort_index(), frequency=frequency)
