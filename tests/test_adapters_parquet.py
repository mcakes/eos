"""FirstRate ingest -> Parquet store -> MarketDataPort round-trip.

Marked `adapter`: touches the filesystem (writes a tiny partitioned Parquet tree
to a tmp dir and reads it back). No network.
"""

from __future__ import annotations

from datetime import date
from pathlib import Path

import pandas as pd
import pytest

from eos.adapters.market_data.duckdb_query import DuckDBQuery
from eos.adapters.market_data.firstrate.ingest import ingest_directory
from eos.adapters.market_data.parquet import ParquetMarketData
from eos.domain.instruments import equity, macro
from eos.domain.panels import BarField, BarPanel
from eos.domain.timeframe import DateRange, Frequency
from eos.ports.market_data import MarketDataError, UnsupportedRequest

pytestmark = pytest.mark.adapter

_HEADER = "DateTime,Open,High,Low,Close,Volume"


def _write_csv(src: Path, symbol: str, rows: list[str]) -> None:
    (src / f"{symbol}_1min.txt").write_text(_HEADER + "\n" + "\n".join(rows) + "\n")


@pytest.fixture
def store(tmp_path: Path) -> Path:
    src, dst = tmp_path / "raw", tmp_path / "store"
    src.mkdir()
    _write_csv(src, "AAPL", [
        "2024-01-02 09:30:00,100,101,99,100.5,1000",
        "2024-01-02 09:31:00,100.5,102,100,101.5,1200",
        "2024-01-02 09:32:00,101.5,103,101,102.5,900",
    ])
    _write_csv(src, "MSFT", [
        "2024-01-02 09:30:00,200,201,199,200.5,500",
        "2024-01-02 09:31:00,200.5,202,200,201.5,600",
        "2024-01-02 09:32:00,201.5,203,201,202.5,700",
    ])
    report = ingest_directory(src=src, dst=dst, source_tz="US/Eastern")
    assert report.symbols_processed == 2
    assert report.partitions_written == 2
    assert report.errors == []
    return dst


def test_bars_round_trip(store: Path) -> None:
    port = ParquetMarketData(store)
    window = DateRange(date(2024, 1, 1), date(2024, 1, 3))
    panel = port.bars(
        [equity("AAPL"), equity("MSFT")],
        window,
        Frequency.MINUTE_1,
        fields=[BarField.CLOSE, BarField.VOLUME],
    )
    assert isinstance(panel, BarPanel)
    assert panel.instruments == (equity("AAPL"), equity("MSFT"))
    assert isinstance(panel.frame.index, pd.DatetimeIndex)
    assert panel.frame.index.tz is not None  # tz-aware UTC
    assert len(panel.frame) == 3
    close = panel.field(BarField.CLOSE)
    assert close.frame[equity("AAPL")].tolist() == [100.5, 101.5, 102.5]
    # 09:30 US/Eastern -> 14:30 UTC
    assert panel.frame.index[0] == pd.Timestamp("2024-01-02 14:30", tz="UTC")


def test_capabilities_reject_coarser_frequency(store: Path) -> None:
    port = ParquetMarketData(store)
    window = DateRange(date(2024, 1, 1), date(2024, 1, 3))
    with pytest.raises(UnsupportedRequest):
        port.bars([equity("AAPL")], window, Frequency.MINUTE_5)


def test_capabilities_reject_non_equity(store: Path) -> None:
    port = ParquetMarketData(store)
    window = DateRange(date(2024, 1, 1), date(2024, 1, 3))
    with pytest.raises(UnsupportedRequest):
        port.bars([macro("CPI")], window, Frequency.MINUTE_1)


def test_missing_instrument_fails_loud(store: Path) -> None:
    port = ParquetMarketData(store)
    window = DateRange(date(2024, 1, 1), date(2024, 1, 3))
    with pytest.raises(MarketDataError, match="missing"):
        port.bars([equity("AAPL"), equity("NVDA")], window, Frequency.MINUTE_1)


def test_duckdb_query_over_store(store: Path) -> None:
    result = DuckDBQuery(store).query(
        "SELECT count(*) AS n FROM read_parquet('AAPL/**/*.parquet')"
    )
    assert int(result["n"].iloc[0]) == 3
