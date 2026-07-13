"""The composition root.

The one module allowed to know that Yahoo exists. Everything above depends on
`MarketDataPort`; here we decide, once, what that protocol is made of.

Note the layering of decorators — routing under synthetic under caching:

    Caching( Synthetic( Routing([ Fred, Yahoo ]) ) )

Read outwards. Routing picks the source per instrument. Synthetic intercepts
intraday requests and bridges them off whatever daily data routing returned.
Caching sits outermost so it memoises the *final* answer, synthetic paths
included — which is what makes a notebook reproducible across restarts.
"""

from __future__ import annotations

from pathlib import Path

from eos.adapters.market_data.cache import CachingMarketData
from eos.adapters.market_data.fred import FredMarketData
from eos.adapters.market_data.parquet import ParquetMarketData
from eos.adapters.market_data.reference_data import StaticReferenceData
from eos.adapters.market_data.routing import RoutingMarketData
from eos.adapters.market_data.synthetic import SyntheticIntradayMarketData
from eos.adapters.market_data.yahoo import YahooMarketData
from eos.composition.settings import Profile, Settings
from eos.ports.market_data import MarketDataPort


def build_market_data(settings: Settings | None = None) -> MarketDataPort:
    settings = settings or Settings()

    if settings.profile is Profile.WORK:
        from eos.adapters.market_data.vendor import VendorMarketData

        source: MarketDataPort = VendorMarketData()
    else:
        # FRED first: it is the specialist for MACRO, and routing takes the
        # first backend that admits the instrument. Routing resolves each symbol's
        # asset class through the reference-data port — static at home, the vendor
        # security master at work.
        reference_data = StaticReferenceData()
        source = RoutingMarketData(
            [FredMarketData(), YahooMarketData()], reference_data
        )
        source = SyntheticIntradayMarketData(source, seed=settings.synthetic_seed)

    return CachingMarketData(source, settings.cache_dir, refresh=settings.cache_refresh)


def build_parquet_market_data(
    root: Path, settings: Settings | None = None
) -> MarketDataPort:
    """The local intraday store, wrapped in the same caching decorator.

    A `ParquetMarketData` is a `MarketDataPort` like any other, so it composes
    under `CachingMarketData` — memoising reads of the partitioned store the
    FirstRate ingest produced. Point it at a root that ingest has populated.
    """
    settings = settings or Settings()
    source: MarketDataPort = ParquetMarketData(root)
    return CachingMarketData(source, settings.cache_dir, refresh=settings.cache_refresh)
