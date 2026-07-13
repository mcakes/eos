"""The market-data port.

Every adapter answers the same question — "bars for these instruments over this
range at this frequency" — but they differ wildly in what they *can* answer.
Yahoo will not give you a year of 1-minute bars; a vendor feed will. Rather than
let that difference surface as a mysterious empty frame, each adapter publishes
`capabilities`, and callers that need something unsupported get a loud
`UnsupportedRequest` at the boundary.

This is what makes the home/work swap safe: the same use case runs against a
free adapter, a synthetic adapter, or the real vendor, and the only thing that
changes is which of them is wired in — and whether it refuses.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date
from typing import Protocol, runtime_checkable

from eos.domain.instruments import AssetClass
from eos.domain.panels import BarField, BarPanel
from eos.domain.timeframe import DateRange, Frequency


class MarketDataError(Exception):
    pass


class UnsupportedRequest(MarketDataError):
    """The adapter cannot serve this request — wrong frequency, asset class, or era."""


@dataclass(frozen=True)
class Capabilities:
    frequencies: frozenset[Frequency]
    asset_classes: frozenset[AssetClass]
    fields: frozenset[BarField]
    earliest: date | None = None
    max_lookback_days: dict[Frequency, int] | None = None
    """Vendors cap intraday history (Yahoo: 30d of 1m bars). None means no cap."""
    point_in_time: bool = False
    """True if the adapter reproduces what was knowable at `as_of` — no restatements,
    no survivorship. Free sources are never point-in-time; assume False and say so."""

    def serves(self, asset_class: AssetClass) -> bool:
        """Whether this adapter admits the asset class. The router resolves a
        symbol's class through `ReferenceDataPort` and asks this — asset class is
        no longer carried on the instrument identity, so it cannot be read off it."""
        return asset_class in self.asset_classes

    def check(self, frequency: Frequency, window: DateRange) -> None:
        """Validate a request's frequency and time span. Asset-class admission is
        the router's decision (see `serves`); everything here is symbol-agnostic."""
        if frequency not in self.frequencies:
            raise UnsupportedRequest(
                f"frequency {frequency} not served; available: "
                f"{sorted(f.value for f in self.frequencies)}"
            )
        if self.earliest and window.start < self.earliest:
            raise UnsupportedRequest(f"history begins {self.earliest}, asked for {window.start}")
        cap = (self.max_lookback_days or {}).get(frequency)
        if cap is not None and window.days > cap:
            raise UnsupportedRequest(
                f"{frequency} history capped at {cap}d, asked for {window.days}d"
            )


@runtime_checkable
class MarketDataPort(Protocol):
    @property
    def capabilities(self) -> Capabilities: ...

    def bars(
        self,
        instruments: Sequence[str],
        window: DateRange,
        frequency: Frequency,
        fields: Sequence[BarField] = (BarField.CLOSE,),
    ) -> BarPanel:
        """Adjusted OHLCV. Raises `UnsupportedRequest` rather than returning empty."""
        ...
