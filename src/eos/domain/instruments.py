"""Vendor-neutral instrument identity.

The single most corrosive coupling in a market-data codebase is letting a vendor's
symbology leak into the analytics. `^GSPC` (Yahoo), `SPX Index` (Bloomberg), and
`.SPX` (Refinitiv) all name the same thing; analytics code should never have to
know which. Adapters translate at the boundary, in both directions.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum


class AssetClass(StrEnum):
    EQUITY = "equity"
    INDEX = "index"
    RATE = "rate"
    FX = "fx"
    CREDIT = "credit"
    COMMODITY = "commodity"
    VOLATILITY = "volatility"
    MACRO = "macro"
    """Economic series (CPI, payrolls). Observable, not tradable — no return series."""


@dataclass(frozen=True, slots=True, order=True)
class InstrumentId:
    """Canonical identity, stable across data vendors.

    Deliberately *not* a bare string: an `AssetClass` lets adapters route
    (equities to one feed, macro to FRED) and lets analytics refuse to compute,
    say, a return on a MACRO series.
    """

    asset_class: AssetClass
    symbol: str

    def __post_init__(self) -> None:
        if not self.symbol:
            raise ValueError("InstrumentId.symbol must be non-empty")

    def __str__(self) -> str:
        return f"{self.asset_class.value}:{self.symbol}"

    @classmethod
    def parse(cls, text: str) -> InstrumentId:
        asset_class, sep, symbol = text.partition(":")
        if not sep:
            raise ValueError(f"expected '<asset_class>:<symbol>', got {text!r}")
        return cls(AssetClass(asset_class), symbol)

    @property
    def is_tradable(self) -> bool:
        return self.asset_class is not AssetClass.MACRO


def equity(symbol: str) -> InstrumentId:
    return InstrumentId(AssetClass.EQUITY, symbol)


def index(symbol: str) -> InstrumentId:
    return InstrumentId(AssetClass.INDEX, symbol)


def macro(symbol: str) -> InstrumentId:
    return InstrumentId(AssetClass.MACRO, symbol)
