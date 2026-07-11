"""Route a request to whichever adapter can actually serve it.

The universe is cross-asset even when the inference target is not: to explain the
S&P you want single names, rates, the dollar, and oil, and no single free source
carries all four. Routing keeps that fragmentation out of the use cases.
"""

from __future__ import annotations

from collections.abc import Sequence

import pandas as pd

from eos.domain.instruments import InstrumentId
from eos.domain.panels import BarField, BarPanel
from eos.domain.timeframe import DateRange, Frequency
from eos.ports.market_data import (
    Capabilities,
    MarketDataPort,
    UnsupportedRequest,
)


class RoutingMarketData:
    """Implements `MarketDataPort` over an ordered list of backends.

    First adapter whose capabilities admit the instrument wins, so order encodes
    preference: put the specialist (FRED for macro) before the generalist.
    """

    def __init__(self, backends: Sequence[MarketDataPort]) -> None:
        if not backends:
            raise ValueError("RoutingMarketData needs at least one backend")
        self._backends = tuple(backends)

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
        instruments: Sequence[InstrumentId],
        window: DateRange,
        frequency: Frequency,
        fields: Sequence[BarField] = (BarField.CLOSE,),
    ) -> BarPanel:
        groups: dict[int, list[InstrumentId]] = {}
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

    def _route(self, instrument: InstrumentId, frequency: Frequency, window: DateRange) -> int:
        for idx, backend in enumerate(self._backends):
            try:
                backend.capabilities.check([instrument], frequency, window)
            except UnsupportedRequest:
                continue
            return idx
        raise UnsupportedRequest(f"no backend serves {instrument} at {frequency} over {window}")
