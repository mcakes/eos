"""Instrument identity and classification.

Identity is a plain `str`: the internal symbol that is the primary key everywhere
above the adapters. It is deliberately *not* a rich value object. What an
instrument *is* — its asset class, sector, currency, vendor tickers — is reference
data, resolved by lookup through `ReferenceDataPort`/`SymbologyPort`, not baked
into the key. That keeps a single source of truth (the ref-data client) and lets
the symbol stay vendor-neutral without carrying denormalised attributes that can
drift.

`AssetClass` lives here as shared vocabulary — it is what `ReferenceDataPort.
asset_class` returns and what adapters declare in their `Capabilities` — but it is
a property of an instrument, looked up, never part of its identity.
"""

from __future__ import annotations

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
