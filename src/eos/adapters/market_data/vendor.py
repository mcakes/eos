"""Placeholder for the work vendor feed.

Intentionally unimplemented. The point of this file is that it is the *only*
thing that needs writing when eos moves to a desk: everything above `ports` is
already written against the protocol, and the composition root already knows how
to select a profile.

Implementation notes for whoever picks this up:

* `capabilities` is the contract. Set `point_in_time=True` only if the feed
  really does reproduce as-of-date state, including index membership.
* Batch and rate-limit inside `bars`. The port promises one call, not one
  request; callers already ask for whole universes at once.
* Translate to `InstrumentId` at the boundary, in a `SymbologyPort` backed by
  the security master. Do not let vendor tickers past this module.
* Wrap in `CachingMarketData` at composition, not here.
"""

from __future__ import annotations

from collections.abc import Sequence

from eos.domain.instruments import InstrumentId
from eos.domain.panels import BarField, BarPanel
from eos.domain.timeframe import DateRange, Frequency
from eos.ports.market_data import Capabilities


class VendorMarketData:
    """Implements `MarketDataPort`."""

    @property
    def capabilities(self) -> Capabilities:
        raise NotImplementedError("declare the vendor's real capabilities here")

    def bars(
        self,
        instruments: Sequence[InstrumentId],
        window: DateRange,
        frequency: Frequency,
        fields: Sequence[BarField] = (BarField.CLOSE,),
    ) -> BarPanel:
        raise NotImplementedError("wire the vendor SDK here; translate symbology at this boundary")
