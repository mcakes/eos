"""Panel value objects: a validated wide frame of instruments over time.

These wrap `pandas.DataFrame` rather than replace it. Pandas is treated as a
language-level data structure (like `list`), not as an I/O dependency — the core
may use it, but the invariants live here so that no analytic has to re-check
them: sorted unique index, `InstrumentId` columns, float dtype, known frequency.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace
from enum import StrEnum
from typing import Self, cast

import pandas as pd

from eos.domain.instruments import InstrumentId
from eos.domain.timeframe import DateRange, Frequency


class BarField(StrEnum):
    OPEN = "open"
    HIGH = "high"
    LOW = "low"
    CLOSE = "close"
    VOLUME = "volume"
    VWAP = "vwap"


class ReturnKind(StrEnum):
    LOG = "log"
    """Additive across time — the only kind that may be summed over periods."""
    SIMPLE = "simple"
    """Additive across instruments — the only kind that may be portfolio-weighted."""
    STANDARDISED = "standardised"
    """Divided by conditional volatility. Additive over nothing; summing is
    meaningless. Use for correlation and factor estimation, never for P&L."""


@dataclass(frozen=True)
class Panel:
    """Wide frame indexed by timestamp, one column per instrument."""

    frame: pd.DataFrame
    frequency: Frequency

    def __post_init__(self) -> None:
        frame = self.frame
        if not isinstance(frame.index, pd.DatetimeIndex):
            raise TypeError(
                f"panel index must be a DatetimeIndex, got {type(frame.index).__name__}"
            )
        if frame.index.has_duplicates:
            dupes = frame.index[frame.index.duplicated()].unique()[:3].tolist()
            raise ValueError(f"panel index has duplicate timestamps, e.g. {dupes}")
        bad = [c for c in frame.columns if not isinstance(c, InstrumentId)]
        if bad:
            raise TypeError(f"panel columns must be InstrumentId, got {bad[:3]}")

        # Normalise rather than reject: sorting and float coercion are never
        # semantically surprising, and every caller downstream assumes both.
        if not frame.index.is_monotonic_increasing:
            frame = frame.sort_index()
        frame = frame.astype("float64")
        object.__setattr__(self, "frame", frame)

    @property
    def instruments(self) -> tuple[InstrumentId, ...]:
        return tuple(cast("list[InstrumentId]", self.frame.columns.tolist()))

    def __len__(self) -> int:
        return len(self.frame)

    def select(self, instruments: Sequence[InstrumentId]) -> Self:
        missing = set(instruments) - set(self.frame.columns)
        if missing:
            raise KeyError(f"not in panel: {sorted(map(str, missing))}")
        return replace(self, frame=self.frame.loc[:, list(instruments)])

    def slice(self, window: DateRange) -> Self:
        mask = (self.frame.index >= pd.Timestamp(window.start)) & (
            self.frame.index < pd.Timestamp(window.end)
        )
        return replace(self, frame=self.frame.loc[mask])

    def dropna_instruments(self, min_coverage: float = 0.95) -> Self:
        """Drop thin columns — new listings, delistings, illiquid names.

        A wide universe always has ragged coverage; PCA and covariance estimation
        are extremely sensitive to it, so this is a required step, not a nicety.
        """
        coverage = self.frame.notna().mean()
        return replace(self, frame=self.frame.loc[:, coverage >= min_coverage])


@dataclass(frozen=True)
class PricePanel(Panel):
    """Adjusted prices. Adapters are responsible for corporate-action adjustment."""


@dataclass(frozen=True)
class ReturnPanel(Panel):
    kind: ReturnKind = ReturnKind.LOG

    def series(self, instrument: InstrumentId) -> pd.Series:
        return self.frame[instrument]


@dataclass(frozen=True)
class BarPanel:
    """OHLCV. Columns are a `(instrument, field)` MultiIndex."""

    frame: pd.DataFrame
    frequency: Frequency

    def __post_init__(self) -> None:
        if not isinstance(self.frame.columns, pd.MultiIndex) or self.frame.columns.nlevels != 2:
            raise TypeError("BarPanel columns must be a 2-level (instrument, field) MultiIndex")

    def field(self, field: BarField) -> PricePanel:
        sub = cast("pd.DataFrame", self.frame.xs(field, axis=1, level=1))
        return PricePanel(frame=sub, frequency=self.frequency)

    @property
    def instruments(self) -> tuple[InstrumentId, ...]:
        level = cast("list[InstrumentId]", self.frame.columns.get_level_values(0).tolist())
        return tuple(dict.fromkeys(level))
