"""Reference data: what an instrument *is*, and what an index contains.

Identity is just the symbol (a `str`); everything an instrument *is* — its asset
class, sector, currency — is resolved here, by lookup. At home this is a small
static table; at work it is the vendor's security master. Keeping these behind the
port is what lets the symbol stay a bare primary key with a single source of truth
for its attributes.
"""

from __future__ import annotations

from datetime import date
from typing import Protocol, runtime_checkable

from eos.domain.instruments import AssetClass


@runtime_checkable
class ReferenceDataPort(Protocol):
    def asset_class(self, symbol: str) -> AssetClass:
        """The instrument's asset class. Drives routing (macro → FRED, the rest →
        Yahoo) and any classification a caller needs; it is a looked-up property,
        not part of the symbol."""
        ...

    def constituents(self, index: str, as_of: date) -> tuple[str, ...]:
        """Index members as of a date.

        `as_of` is not decoration. Taking today's S&P 500 and running it back
        through history is survivorship bias, and it inflates every backtest and
        every factor return you estimate from it. Free adapters cannot do this
        honestly and should say so via `Capabilities.point_in_time`; work
        adapters can, and must.
        """
        ...

    def sector(self, instrument: str, as_of: date) -> str | None: ...

    def currency(self, instrument: str) -> str: ...
