"""Unit tests for the Panel-native resample and gaps helpers."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from eos.analytics.gaps import report_gaps
from eos.analytics.resample import resample_prices, resample_returns
from eos.domain.instruments import equity
from eos.domain.panels import PricePanel, ReturnKind, ReturnPanel
from eos.domain.timeframe import Frequency


def _minute_index(n: int) -> pd.DatetimeIndex:
    return pd.date_range("2024-01-02 09:30", periods=n, freq="1min", tz="UTC")


def test_resample_prices_takes_last_in_bar() -> None:
    ids = [equity("A"), equity("B")]
    frame = pd.DataFrame(
        np.arange(10, dtype=float).reshape(5, 2), index=_minute_index(5), columns=ids
    )
    prices = PricePanel(frame=frame, frequency=Frequency.MINUTE_1)
    out = resample_prices(prices, Frequency.MINUTE_5)
    assert out.frequency is Frequency.MINUTE_5
    assert len(out) == 1
    # Last row of the 5-minute bar is the 5th minute (values 8, 9)
    assert out.frame.iloc[0].tolist() == [8.0, 9.0]


def test_resample_returns_sums_log_returns() -> None:
    ids = [equity("A")]
    frame = pd.DataFrame(
        [[0.01], [0.02], [-0.01], [0.03], [0.00]], index=_minute_index(5), columns=ids
    )
    returns = ReturnPanel(frame=frame, frequency=Frequency.MINUTE_1, kind=ReturnKind.LOG)
    out = resample_returns(returns, Frequency.MINUTE_5)
    assert len(out) == 1
    np.testing.assert_allclose(out.frame.iloc[0, 0], 0.05)


def test_resample_returns_rejects_non_log() -> None:
    ids = [equity("A")]
    frame = pd.DataFrame([[0.01], [0.02]], index=_minute_index(2), columns=ids)
    returns = ReturnPanel(frame=frame, frequency=Frequency.MINUTE_1, kind=ReturnKind.SIMPLE)
    with pytest.raises(ValueError, match="log returns"):
        resample_returns(returns, Frequency.MINUTE_5)


def test_report_gaps_counts_missing_and_longest_run() -> None:
    ids = [equity("A"), equity("B")]
    frame = pd.DataFrame(
        {
            ids[0]: [1.0, np.nan, np.nan, 4.0, 5.0],
            ids[1]: [1.0, 2.0, 3.0, 4.0, 5.0],
        },
        index=_minute_index(5),
    )
    panel = ReturnPanel(frame=frame, frequency=Frequency.MINUTE_1)
    reports = {r.instrument: r for r in report_gaps(panel)}
    assert reports[ids[0]].missing_bars == 2
    assert reports[ids[0]].longest_gap_bars == 2
    assert reports[ids[0]].expected_bars == 5
    assert reports[ids[1]].missing_bars == 0
