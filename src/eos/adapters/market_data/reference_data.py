"""Static reference data — the home-stack `ReferenceDataPort`.

Plays the role the vendor security master plays at work: given a symbol, say what
it *is*. The only attribute the free stack actually needs is `asset_class`, which
drives routing (macro → FRED, the rest → Yahoo); the rest are best-effort.

Unknown symbols default to `EQUITY`. The free universe is overwhelmingly single
names, and an unrecognised ticker is far more likely to be one than a rates or
macro series — and defaulting to equity routes it to Yahoo, which is where an
arbitrary ticker belongs.
"""

from __future__ import annotations

from datetime import date

from eos.domain.instruments import AssetClass

_ASSET_CLASS: dict[str, AssetClass] = {
    "SPX": AssetClass.INDEX,
    "NDX": AssetClass.INDEX,
    "RUT": AssetClass.INDEX,
    "VIX": AssetClass.VOLATILITY,
    "UST10Y": AssetClass.RATE,
    "UST2Y": AssetClass.RATE,
    "DXY": AssetClass.FX,
    "WTI": AssetClass.COMMODITY,
    "GOLD": AssetClass.COMMODITY,
    # FRED macro/rate series carry their native id as the canonical symbol.
    "CPIAUCSL": AssetClass.MACRO,
    "CPI": AssetClass.MACRO,
    "UNRATE": AssetClass.MACRO,
    "PAYEMS": AssetClass.MACRO,
    "GDP": AssetClass.MACRO,
    "GDPC1": AssetClass.MACRO,
    "FEDFUNDS": AssetClass.MACRO,
    "DGS10": AssetClass.RATE,
    "DGS2": AssetClass.RATE,
}


class StaticReferenceData:
    """Implements `ReferenceDataPort` over a static symbol→attribute table."""

    def __init__(self, classifications: dict[str, AssetClass] | None = None) -> None:
        self._classes = {**_ASSET_CLASS, **(classifications or {})}

    def asset_class(self, symbol: str) -> AssetClass:
        return self._classes.get(symbol, AssetClass.EQUITY)

    def constituents(self, index: str, as_of: date) -> tuple[str, ...]:
        # Point-in-time membership is exactly what a free source gets wrong; refuse
        # rather than hand back a survivorship-biased guess. See the port docstring.
        raise NotImplementedError(
            "static reference data has no point-in-time index membership; "
            "supply an IndexComposition directly or use the work adapter"
        )

    def sector(self, instrument: str, as_of: date) -> str | None:
        return None

    def currency(self, instrument: str) -> str:
        return "USD"
