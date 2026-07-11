from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd
import pytest

from eos.domain.instruments import AssetClass, InstrumentId, equity
from eos.domain.panels import Panel
from eos.domain.timeframe import DateRange, Frequency


def test_instrument_id_round_trips_through_string() -> None:
    iid = InstrumentId(AssetClass.INDEX, "SPX")
    assert InstrumentId.parse(str(iid)) == iid


def test_instrument_id_rejects_bare_symbol() -> None:
    with pytest.raises(ValueError, match="asset_class"):
        InstrumentId.parse("SPX")


def test_macro_series_are_not_tradable() -> None:
    assert not InstrumentId(AssetClass.MACRO, "CPIAUCSL").is_tradable
    assert equity("AAPL").is_tradable


def test_date_range_is_half_open() -> None:
    window = DateRange(date(2024, 1, 1), date(2024, 1, 3))
    assert date(2024, 1, 1) in window
    assert date(2024, 1, 3) not in window


def test_date_range_rejects_inverted() -> None:
    with pytest.raises(ValueError, match="inverted"):
        DateRange(date(2024, 1, 3), date(2024, 1, 1))


def test_intraday_frequencies_annualise_by_session_count() -> None:
    assert Frequency.DAILY.periods_per_year == 252
    assert Frequency.MINUTE_1.periods_per_year == 252 * 390
    with pytest.raises(ValueError, match="no fixed period count"):
        _ = Frequency.TICK.periods_per_year


def _frame(index: pd.Index) -> pd.DataFrame:
    return pd.DataFrame({equity("A"): np.arange(len(index), dtype=float)}, index=index)


def test_panel_rejects_non_datetime_index() -> None:
    with pytest.raises(TypeError, match="DatetimeIndex"):
        Panel(frame=_frame(pd.RangeIndex(3)), frequency=Frequency.DAILY)


def test_panel_rejects_duplicate_timestamps() -> None:
    index = pd.DatetimeIndex(["2024-01-01", "2024-01-01", "2024-01-02"])
    with pytest.raises(ValueError, match="duplicate timestamps"):
        Panel(frame=_frame(index), frequency=Frequency.DAILY)


def test_panel_rejects_string_columns() -> None:
    frame = pd.DataFrame({"AAPL": [1.0]}, index=pd.DatetimeIndex(["2024-01-01"]))
    with pytest.raises(TypeError, match="InstrumentId"):
        Panel(frame=frame, frequency=Frequency.DAILY)


def test_panel_sorts_its_index_on_construction() -> None:
    index = pd.DatetimeIndex(["2024-01-03", "2024-01-01", "2024-01-02"])
    panel = Panel(frame=_frame(index), frequency=Frequency.DAILY)
    assert panel.frame.index.is_monotonic_increasing


def test_dropna_instruments_removes_thin_columns() -> None:
    index = pd.bdate_range("2024-01-01", periods=100)
    frame = pd.DataFrame(
        {equity("FULL"): np.ones(100), equity("THIN"): [1.0] * 50 + [np.nan] * 50},
        index=index,
    )
    panel = Panel(frame=frame, frequency=Frequency.DAILY).dropna_instruments(0.95)
    assert panel.instruments == (equity("FULL"),)
