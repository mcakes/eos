"""Translation between canonical `InstrumentId` and a vendor's ticker space."""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from eos.domain.instruments import InstrumentId


class SymbolNotFound(KeyError):
    pass


@runtime_checkable
class SymbologyPort(Protocol):
    def to_vendor(self, instrument: InstrumentId) -> str: ...

    def from_vendor(self, symbol: str) -> InstrumentId: ...
