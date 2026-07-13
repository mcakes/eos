"""Static symbology table.

At work this is replaced by a lookup against the vendor's security master. The
port is the same either way, so nothing above this line changes. Keyed on the
canonical symbol (a `str`) — asset class is no longer part of identity, so the
rule is simply "aliased ticker, or pass through as an equity ticker".
"""

from __future__ import annotations

from eos.ports.symbology import SymbolNotFound

# Only symbols whose Yahoo ticker differs from the canonical symbol need an entry.
_YAHOO_ALIASES: dict[str, str] = {
    "SPX": "^GSPC",
    "NDX": "^NDX",
    "RUT": "^RUT",
    "VIX": "^VIX",
    "UST10Y": "^TNX",
    "UST2Y": "^IRX",
    "DXY": "DX-Y.NYB",
    "WTI": "CL=F",
    "GOLD": "GC=F",
}


class YahooSymbology:
    """Aliased symbols use the table; everything else is assumed an equity ticker
    and passes through unchanged."""

    def __init__(self, extra: dict[str, str] | None = None) -> None:
        self._to_vendor = {**_YAHOO_ALIASES, **(extra or {})}
        self._from_vendor = {v: k for k, v in self._to_vendor.items()}

    def to_vendor(self, symbol: str) -> str:
        return self._to_vendor.get(symbol, symbol)

    def from_vendor(self, symbol: str) -> str:
        if symbol in self._from_vendor:
            return self._from_vendor[symbol]
        if symbol.startswith("^") or "=" in symbol:
            raise SymbolNotFound(f"unmapped Yahoo symbol {symbol!r}")
        return symbol
