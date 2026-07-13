"""Translation between the canonical symbol and a vendor's ticker space."""

from __future__ import annotations

from typing import Protocol, runtime_checkable


class SymbolNotFound(KeyError):
    pass


@runtime_checkable
class SymbologyPort(Protocol):
    def to_vendor(self, symbol: str) -> str: ...

    def from_vendor(self, symbol: str) -> str: ...
