from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pytest

from eos.adapters.market_data.cache import CachingMarketData
from eos.adapters.market_data.reference_data import StaticReferenceData
from eos.adapters.market_data.routing import RoutingMarketData
from eos.adapters.market_data.synthetic import SyntheticIntradayMarketData
from eos.adapters.symbology import YahooSymbology
from eos.domain.instruments import AssetClass
from eos.domain.panels import BarField
from eos.domain.timeframe import DateRange, Frequency
from eos.ports.market_data import Capabilities, MarketDataPort, UnsupportedRequest
from tests.conftest import MARKET, TARGET, FakeMarketData

WINDOW = DateRange(date(2022, 1, 3), date(2023, 6, 1))
REF = StaticReferenceData()


def test_adapters_satisfy_the_port() -> None:
    assert isinstance(FakeMarketData(), MarketDataPort)
    assert isinstance(RoutingMarketData([FakeMarketData()], REF), MarketDataPort)


def test_yahoo_symbology_maps_indices_and_passes_equities_through() -> None:
    sym = YahooSymbology()
    assert sym.to_vendor("SPX") == "^GSPC"
    assert sym.to_vendor("AAPL") == "AAPL"
    assert sym.from_vendor("^GSPC") == "SPX"
    assert sym.from_vendor("AAPL") == "AAPL"


def test_yahoo_symbology_passes_unmapped_symbols_through() -> None:
    # Asset class is no longer on the symbol, so anything without an alias is
    # assumed an equity ticker and passes through; only vendor-shaped tickers
    # (^…, …=…) are refused on the way back.
    sym = YahooSymbology()
    assert sym.to_vendor("CPIAUCSL") == "CPIAUCSL"
    with pytest.raises(KeyError):
        sym.from_vendor("^UNKNOWN")


class _CountingMarketData(FakeMarketData):
    calls = 0

    def bars(self, *args, **kwargs):  # type: ignore[no-untyped-def]
        type(self).calls += 1
        return super().bars(*args, **kwargs)


def test_caching_adapter_serves_the_second_call_from_disk(tmp_path: Path) -> None:
    inner = _CountingMarketData()
    _CountingMarketData.calls = 0
    cached = CachingMarketData(inner, tmp_path)

    first = cached.bars([MARKET, TARGET], WINDOW, Frequency.DAILY, [BarField.CLOSE])
    second = cached.bars([MARKET, TARGET], WINDOW, Frequency.DAILY, [BarField.CLOSE])

    assert _CountingMarketData.calls == 1
    assert first.instruments == second.instruments
    np.testing.assert_allclose(first.frame.to_numpy(), second.frame.to_numpy())


def test_caching_adapter_round_trips_symbol_columns(tmp_path: Path) -> None:
    """Parquet stores string column names; the (symbol, field) columns must
    survive the encode/decode round-trip."""
    cached = CachingMarketData(FakeMarketData(), tmp_path)
    cached.bars([MARKET], WINDOW, Frequency.DAILY, [BarField.CLOSE])
    reloaded = cached.bars([MARKET], WINDOW, Frequency.DAILY, [BarField.CLOSE])
    assert reloaded.instruments == (MARKET,)
    assert reloaded.field(BarField.CLOSE).instruments == (MARKET,)


def test_caching_adapter_keys_on_the_request(tmp_path: Path) -> None:
    inner = _CountingMarketData()
    _CountingMarketData.calls = 0
    cached = CachingMarketData(inner, tmp_path)
    cached.bars([MARKET], WINDOW, Frequency.DAILY)
    cached.bars([TARGET], WINDOW, Frequency.DAILY)
    assert _CountingMarketData.calls == 2


class _MacroOnly:
    capabilities = Capabilities(
        frequencies=frozenset({Frequency.DAILY}),
        asset_classes=frozenset({AssetClass.MACRO}),
        fields=frozenset({BarField.CLOSE}),
    )

    def bars(self, instruments, window, frequency, fields=(BarField.CLOSE,)):  # type: ignore[no-untyped-def]
        raise AssertionError("should not be called for equities")


def test_routing_sends_each_instrument_to_the_first_capable_backend() -> None:
    router = RoutingMarketData([_MacroOnly(), FakeMarketData()], REF)
    panel = router.bars([MARKET, TARGET], WINDOW, Frequency.DAILY)
    assert set(panel.instruments) == {MARKET, TARGET}


def test_routing_capabilities_are_the_union_of_its_backends() -> None:
    router = RoutingMarketData([_MacroOnly(), FakeMarketData()], REF)
    assert AssetClass.MACRO in router.capabilities.asset_classes
    assert AssetClass.EQUITY in router.capabilities.asset_classes


def test_routing_is_not_point_in_time_unless_every_backend_is() -> None:
    assert not RoutingMarketData(
        [_MacroOnly(), FakeMarketData()], REF
    ).capabilities.point_in_time


def test_routing_raises_when_nothing_serves_the_instrument() -> None:
    router = RoutingMarketData([_MacroOnly()], REF)
    with pytest.raises(UnsupportedRequest, match="no backend serves"):
        router.bars([MARKET], WINDOW, Frequency.DAILY)


def test_synthetic_intraday_delegates_daily_requests() -> None:
    synthetic = SyntheticIntradayMarketData(FakeMarketData())
    panel = synthetic.bars([MARKET], WINDOW, Frequency.DAILY)
    assert panel.frequency is Frequency.DAILY


def test_synthetic_intraday_advertises_intraday_frequencies() -> None:
    synthetic = SyntheticIntradayMarketData(FakeMarketData())
    assert Frequency.MINUTE_5 in synthetic.capabilities.frequencies
    assert not synthetic.capabilities.point_in_time


def _intraday_window() -> DateRange:
    return DateRange(date(2023, 3, 1), date(2023, 3, 10))


def test_synthetic_intraday_bars_land_on_the_real_daily_close() -> None:
    """The bridge is pinned: the last bar of each session must equal the true close."""
    fake = FakeMarketData()
    synthetic = SyntheticIntradayMarketData(fake)
    window = _intraday_window()

    panel = synthetic.bars([MARKET], window, Frequency.MINUTE_30, [BarField.CLOSE])
    closes = panel.field(BarField.CLOSE).frame[MARKET]

    session_closes = closes.groupby(closes.index.normalize()).last()
    for day, value in session_closes.items():
        assert value == pytest.approx(fake.prices.loc[day, MARKET], rel=1e-9)


def test_synthetic_intraday_produces_a_full_session_of_bars() -> None:
    synthetic = SyntheticIntradayMarketData(FakeMarketData())
    panel = synthetic.bars([MARKET], _intraday_window(), Frequency.MINUTE_30, [BarField.CLOSE])
    closes = panel.field(BarField.CLOSE).frame[MARKET]
    per_day = closes.groupby(closes.index.normalize()).size()
    assert (per_day == 390 // 30).all()


def test_synthetic_intraday_ohlc_is_internally_consistent() -> None:
    synthetic = SyntheticIntradayMarketData(FakeMarketData())
    fields = [BarField.OPEN, BarField.HIGH, BarField.LOW, BarField.CLOSE]
    panel = synthetic.bars([MARKET], _intraday_window(), Frequency.MINUTE_5, fields)
    frame = panel.frame[MARKET]
    assert (frame[BarField.HIGH] >= frame[[BarField.OPEN, BarField.CLOSE]].max(axis=1)).all()
    assert (frame[BarField.LOW] <= frame[[BarField.OPEN, BarField.CLOSE]].min(axis=1)).all()


def test_synthetic_intraday_is_reproducible() -> None:
    window = _intraday_window()
    a = SyntheticIntradayMarketData(FakeMarketData(), seed=1)
    b = SyntheticIntradayMarketData(FakeMarketData(), seed=1)
    left = a.bars([MARKET], window, Frequency.MINUTE_30).frame.to_numpy()
    right = b.bars([MARKET], window, Frequency.MINUTE_30).frame.to_numpy()
    np.testing.assert_allclose(left, right)


def test_synthetic_intraday_differs_between_seeds() -> None:
    window = _intraday_window()
    a = SyntheticIntradayMarketData(FakeMarketData(), seed=1)
    b = SyntheticIntradayMarketData(FakeMarketData(), seed=2)
    left = a.bars([MARKET], window, Frequency.MINUTE_30).frame.to_numpy()
    right = b.bars([MARKET], window, Frequency.MINUTE_30).frame.to_numpy()
    assert not np.allclose(left, right)


def test_synthetic_intraday_needs_a_prior_close_to_bridge_from() -> None:
    fake = FakeMarketData()
    synthetic = SyntheticIntradayMarketData(fake)
    first_day = fake.prices.index[0].date()
    window = DateRange(first_day, first_day + timedelta(days=2))
    with pytest.raises(UnsupportedRequest, match="no daily close before"):
        synthetic.bars([MARKET], window, Frequency.MINUTE_5)


def test_unsupported_frequency_is_rejected_at_the_boundary() -> None:
    with pytest.raises(UnsupportedRequest, match="frequency"):
        FakeMarketData().bars([MARKET], WINDOW, Frequency.MINUTE_1)


def test_capabilities_report_which_asset_classes_they_serve() -> None:
    # Asset-class admission is the router's decision, made via `serves` — the
    # capability no longer reads a class off the instrument.
    caps = Capabilities(
        frequencies=frozenset({Frequency.DAILY}),
        asset_classes=frozenset({AssetClass.EQUITY}),
        fields=frozenset({BarField.CLOSE}),
    )
    assert caps.serves(AssetClass.EQUITY)
    assert not caps.serves(AssetClass.FX)


def test_capped_intraday_lookback_is_rejected() -> None:
    caps = Capabilities(
        frequencies=frozenset({Frequency.MINUTE_1}),
        asset_classes=frozenset({AssetClass.EQUITY}),
        fields=frozenset({BarField.CLOSE}),
        max_lookback_days={Frequency.MINUTE_1: 30},
    )
    with pytest.raises(UnsupportedRequest, match="capped at 30d"):
        caps.check(Frequency.MINUTE_1, WINDOW)
