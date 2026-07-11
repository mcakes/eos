"""Parquet-backed `MarketDataPort` — the local intraday store.

Reads the partitioned layout the FirstRate ingest writes
(``<root>/<symbol>/year=YYYY/month=MM/data.parquet``), one hive-partitioned tree
per symbol with tz-aware UTC minute bars. Unlike Yahoo this *is* the real
intraday texture, so it is the "work" story the README describes — but it still
publishes `capabilities`, so a request it can't serve (a coarser frequency, a
non-equity) fails loudly at the boundary rather than returning a thin frame.

Resampling to coarser bars is deliberately not done here; it lives in
`analytics.resample`, so the adapter stays a faithful reader of what was stored.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import pandas as pd
import pyarrow.dataset as ds

from eos.domain.instruments import AssetClass, InstrumentId
from eos.domain.panels import BarField, BarPanel
from eos.domain.timeframe import DateRange, Frequency
from eos.ports.market_data import Capabilities, MarketDataError

CAPABILITIES = Capabilities(
    frequencies=frozenset({Frequency.MINUTE_1}),
    asset_classes=frozenset({AssetClass.EQUITY}),
    fields=frozenset(
        {BarField.OPEN, BarField.HIGH, BarField.LOW, BarField.CLOSE, BarField.VOLUME}
    ),
    earliest=None,
    max_lookback_days=None,
    point_in_time=False,
)


class ParquetStoreError(MarketDataError):
    """A partition could not be read. A port-level error; adapters map to it."""


class ParquetMarketData:
    """Implements `MarketDataPort` over a FirstRate-style partitioned store."""

    def __init__(self, root: Path) -> None:
        self._root = Path(root)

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
            raise MarketDataError(f"Parquet store does not serve fields {sorted(unknown)}")

        start = pd.Timestamp(window.start, tz="UTC")
        end = pd.Timestamp(window.end, tz="UTC")  # half-open [start, end)

        columns: dict[tuple[InstrumentId, BarField], pd.Series] = {}
        missing: list[InstrumentId] = []
        for instrument in instruments:
            frame = self._load_symbol(instrument.symbol, list(fields), start, end)
            if frame is None:
                missing.append(instrument)
                continue
            for field in fields:
                columns[(instrument, field)] = frame[field.value]

        if not columns:
            names = sorted(map(str, instruments))
            raise MarketDataError(
                f"Parquet store has no data for any of {names} over {window}"
            )
        if missing:
            raise MarketDataError(
                f"Parquet store missing {sorted(map(str, missing))} over {window}"
            )

        panel = pd.DataFrame(columns)
        panel.columns = pd.MultiIndex.from_tuples(list(columns))
        return BarPanel(frame=panel.sort_index(), frequency=frequency)

    def _load_symbol(
        self,
        symbol: str,
        fields: list[BarField],
        start: pd.Timestamp,
        end: pd.Timestamp,
    ) -> pd.DataFrame | None:
        sym_dir = self._root / symbol
        if not sym_dir.exists():
            return None
        wanted = ["timestamp", *(f.value for f in fields)]
        try:
            dataset = ds.dataset(sym_dir, format="parquet", partitioning="hive")
            table = dataset.to_table(columns=wanted)
        except Exception as exc:
            raise ParquetStoreError(f"failed to read {sym_dir}: {exc}") from exc
        if table.num_rows == 0:
            return None
        frame = table.to_pandas().set_index("timestamp")
        frame.index = pd.to_datetime(frame.index, utc=True)
        frame = frame.sort_index()
        frame = frame.loc[(frame.index >= start) & (frame.index < end)]
        if frame.empty:
            return None
        return frame
