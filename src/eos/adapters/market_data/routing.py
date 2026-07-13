"""Route a request to whichever adapter can actually serve it.

The universe is cross-asset even when the inference target is not: to explain the
S&P you want single names, rates, the dollar, and oil, and no single free source
carries all four. Routing keeps that fragmentation out of the use cases.
"""

from __future__ import annotations

from collections.abc import Sequence

import pandas as pd

from eos.domain.panels import BarField, BarPanel
from eos.domain.timeframe import DateRange, Frequency
from eos.ports.market_data import (
    Capabilities,
    MarketDataPort,
    UnsupportedRequest,
)
from eos.ports.reference_data import ReferenceDataPort


class RoutingMarketData:
    """Implements `MarketDataPort` over an ordered list of backends.

    First adapter whose capabilities admit the instrument wins, so order encodes
    preference: put the specialist (FRED for macro) before the generalist. Asset
    class is no longer carried on the symbol, so routing resolves it through a
    `ReferenceDataPort` — the same lookup the work security master provides.
    """

    def __init__(
        self, backends: Sequence[MarketDataPort], reference_data: ReferenceDataPort
    ) -> None:
        if not backends:
            raise ValueError("RoutingMarketData needs at least one backend")
        self._backends = tuple(backends)
        self._reference_data = reference_data

    @property
    def capabilities(self) -> Capabilities:
        """The union of what the backends can do — which is what this port can do."""
        caps = [b.capabilities for b in self._backends]
        earliest = [c.earliest for c in caps if c.earliest]
        return Capabilities(
            frequencies=frozenset().union(*(c.frequencies for c in caps)),
            asset_classes=frozenset().union(*(c.asset_classes for c in caps)),
            fields=frozenset().union(*(c.fields for c in caps)),
            earliest=min(earliest) if earliest else None,
            point_in_time=all(c.point_in_time for c in caps),
        )

    def bars(
        self,
        instruments: Sequence[str],
        window: DateRange,
        frequency: Frequency,
        fields: Sequence[BarField] = (BarField.CLOSE,),
    ) -> BarPanel:
        groups: dict[int, list[str]] = {}
        for instrument in instruments:
            groups.setdefault(self._route(instrument, frequency, window), []).append(instrument)

        panels = [
            self._backends[idx].bars(group, window, frequency, fields)
            for idx, group in groups.items()
        ]
        if len(panels) == 1:
            return panels[0]

        # Outer join: a macro series on a different calendar must not silently
        # truncate the equity panel. Callers decide how to fill; see `align`.
        frame = pd.concat([p.frame for p in panels], axis=1).sort_index()
        return BarPanel(frame=frame, frequency=frequency)

    def _route(self, instrument: str, frequency: Frequency, window: DateRange) -> int:
        asset_class = self._reference_data.asset_class(instrument)
        for idx, backend in enumerate(self._backends):
            caps = backend.capabilities
            if not caps.serves(asset_class):
                continue
            try:
                caps.check(frequency, window)
            except UnsupportedRequest:
                continue
            return idx
        raise UnsupportedRequest(
            f"no backend serves {instrument} ({asset_class}) at {frequency} over {window}"
        )
