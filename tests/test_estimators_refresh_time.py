import numpy as np
import pandas as pd
import pytest

from eos.analytics.estimators._refresh_time import refresh_time_align


def _aligned_frame(n: int = 5) -> pd.DataFrame:
    idx = pd.date_range("2024-01-02 09:30", periods=n, freq="1min", tz="UTC")
    return pd.DataFrame(
        {"AAPL": [0.01] * n, "MSFT": [0.02] * n},
        index=idx,
    )


def test_refresh_time_is_no_op_on_aligned_data() -> None:
    rets = _aligned_frame(5)
    out = refresh_time_align(rets)
    pd.testing.assert_frame_equal(out, rets)


def test_refresh_time_emits_at_each_synchronisation_with_forward_fill() -> None:
    """Hand-constructed irregular tick-style data:
       AAPL has obs at t0, t1, t3; MSFT at t0, t2, t3.

    Refresh times are t0 (both seen at t0), t2 (MSFT updated since t0; AAPL
    last value forward-filled from t1), and t3 (both updated since t2).

    Each emitted row carries the most-recent non-NaN value per column —
    BNHLS 2011 refresh-time sampling."""
    idx = pd.DatetimeIndex(
        ["2024-01-02 09:30", "2024-01-02 09:31", "2024-01-02 09:32",
         "2024-01-02 09:33"],
        tz="UTC",
    )
    rets = pd.DataFrame(
        {"AAPL": [0.01, 0.02, np.nan, 0.03],
         "MSFT": [0.01, np.nan, 0.02, 0.03]},
        index=idx,
    )
    out = refresh_time_align(rets)
    assert list(out.index) == [idx[0], idx[2], idx[3]]
    # At t2: AAPL forward-filled from t1 (0.02), MSFT observed at t2 (0.02)
    assert out.loc[idx[2], "AAPL"] == 0.02
    assert out.loc[idx[2], "MSFT"] == 0.02
    # At t3: both observed at t3
    assert out.loc[idx[3], "AAPL"] == 0.03
    assert out.loc[idx[3], "MSFT"] == 0.03


def test_refresh_time_rejects_naive_index() -> None:
    rets = _aligned_frame(3).tz_localize(None)
    with pytest.raises(ValueError, match="tz-aware"):
        refresh_time_align(rets)


def test_refresh_time_empty_input_returns_empty_output() -> None:
    empty = pd.DataFrame(
        columns=["AAPL", "MSFT"],
        index=pd.DatetimeIndex([], tz="UTC"),
    )
    out = refresh_time_align(empty)
    assert out.empty
    assert list(out.columns) == ["AAPL", "MSFT"]
