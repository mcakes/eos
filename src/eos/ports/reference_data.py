"""Reference data: what an instrument *is*, and what an index contains."""

from __future__ import annotations

from datetime import date
from typing import Protocol, runtime_checkable

from eos.domain.instruments import InstrumentId


@runtime_checkable
class ReferenceDataPort(Protocol):
    def constituents(self, index: InstrumentId, as_of: date) -> tuple[InstrumentId, ...]:
        """Index members as of a date.

        `as_of` is not decoration. Taking today's S&P 500 and running it back
        through history is survivorship bias, and it inflates every backtest and
        every factor return you estimate from it. Free adapters cannot do this
        honestly and should say so via `Capabilities.point_in_time`; work
        adapters can, and must.
        """
        ...

    def sector(self, instrument: InstrumentId, as_of: date) -> str | None: ...

    def currency(self, instrument: InstrumentId) -> str: ...
