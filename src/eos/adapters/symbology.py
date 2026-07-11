"""Static symbology tables.

At work this is replaced by a lookup against the vendor's security master. The
port is the same either way, so nothing above this line changes.
"""

from __future__ import annotations

from eos.domain.instruments import AssetClass, InstrumentId
from eos.ports.symbology import SymbolNotFound

# Only instruments whose Yahoo ticker differs from the canonical symbol need an entry.
_YAHOO_ALIASES: dict[InstrumentId, str] = {
    InstrumentId(AssetClass.INDEX, "SPX"): "^GSPC",
    InstrumentId(AssetClass.INDEX, "NDX"): "^NDX",
    InstrumentId(AssetClass.INDEX, "RUT"): "^RUT",
    InstrumentId(AssetClass.VOLATILITY, "VIX"): "^VIX",
    InstrumentId(AssetClass.RATE, "UST10Y"): "^TNX",
    InstrumentId(AssetClass.RATE, "UST2Y"): "^IRX",
    InstrumentId(AssetClass.FX, "DXY"): "DX-Y.NYB",
    InstrumentId(AssetClass.COMMODITY, "WTI"): "CL=F",
    InstrumentId(AssetClass.COMMODITY, "GOLD"): "GC=F",
}


class YahooSymbology:
    """Equities pass through unchanged; everything else needs the alias table."""

    def __init__(self, extra: dict[InstrumentId, str] | None = None) -> None:
        self._to_vendor = {**_YAHOO_ALIASES, **(extra or {})}
        self._from_vendor = {v: k for k, v in self._to_vendor.items()}

    def to_vendor(self, instrument: InstrumentId) -> str:
        if instrument in self._to_vendor:
            return self._to_vendor[instrument]
        if instrument.asset_class is AssetClass.EQUITY:
            return instrument.symbol
        raise SymbolNotFound(f"no Yahoo symbol for {instrument}")

    def from_vendor(self, symbol: str) -> InstrumentId:
        if symbol in self._from_vendor:
            return self._from_vendor[symbol]
        if symbol.startswith("^") or "=" in symbol:
            raise SymbolNotFound(f"unmapped Yahoo symbol {symbol!r}")
        return InstrumentId(AssetClass.EQUITY, symbol)
