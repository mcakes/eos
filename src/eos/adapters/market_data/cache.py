"""A caching decorator over any `MarketDataPort`.

Structurally this is the payoff of the port: `CachingMarketData` implements the
same protocol it wraps, so it composes with any adapter and nothing above knows
it exists. It also keeps you from re-hitting a rate-limited free API a hundred
times while iterating in a notebook.

Deliberately naive: whole-request granularity, keyed on the request, no partial
range stitching. Stitching is where cache bugs live, and a re-fetch is cheap.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from pathlib import Path
from typing import cast

import pandas as pd

from eos.domain.instruments import InstrumentId
from eos.domain.panels import BarField, BarPanel
from eos.domain.timeframe import DateRange, Frequency
from eos.ports.market_data import Capabilities, MarketDataPort


class CachingMarketData:
    """Implements `MarketDataPort` by delegating, with a parquet read-through cache."""

    def __init__(self, inner: MarketDataPort, root: Path, *, refresh: bool = False) -> None:
        self._inner = inner
        self._root = root
        self._refresh = refresh
        root.mkdir(parents=True, exist_ok=True)

    @property
    def capabilities(self) -> Capabilities:
        return self._inner.capabilities

    def bars(
        self,
        instruments: Sequence[InstrumentId],
        window: DateRange,
        frequency: Frequency,
        fields: Sequence[BarField] = (BarField.CLOSE,),
    ) -> BarPanel:
        path = self._root / f"{self._key(instruments, window, frequency, fields)}.parquet"

        if path.exists() and not self._refresh:
            frame = pd.read_parquet(path)
            return BarPanel(frame=self._decode_columns(frame), frequency=frequency)

        panel = self._inner.bars(instruments, window, frequency, fields)
        # Parquet needs string column names; the InstrumentId round-trips via `str`/`parse`.
        # `str(field)` rather than `field.value`: pandas demotes the StrEnum to a bare
        # str when it stores the MultiIndex level, so the enum member is already gone.
        pairs = cast("list[tuple[InstrumentId, BarField]]", panel.frame.columns.tolist())
        encoded = panel.frame.copy()
        encoded.columns = pd.MultiIndex.from_tuples([(str(i), str(f)) for i, f in pairs])
        encoded.to_parquet(path)
        return panel

    @staticmethod
    def _decode_columns(frame: pd.DataFrame) -> pd.DataFrame:
        pairs = cast("list[tuple[str, str]]", frame.columns.tolist())
        frame = frame.copy()
        frame.columns = pd.MultiIndex.from_tuples(
            [(InstrumentId.parse(i), BarField(f)) for i, f in pairs]
        )
        return frame

    def _key(
        self,
        instruments: Sequence[InstrumentId],
        window: DateRange,
        frequency: Frequency,
        fields: Sequence[BarField],
    ) -> str:
        payload = json.dumps(
            {
                "adapter": type(self._inner).__name__,
                "instruments": sorted(str(i) for i in instruments),
                "start": window.start.isoformat(),
                "end": window.end.isoformat(),
                "frequency": frequency.value,
                "fields": sorted(f.value for f in fields),
            },
            sort_keys=True,
        )
        return hashlib.sha256(payload.encode()).hexdigest()[:16]
