"""Synthetic intraday bars, anchored to real daily closes.

You cannot get a year of minute bars for free, but you can build and test every
analytic that consumes them. This adapter takes a real daily source and fills in
each session with a Brownian bridge that starts at yesterday's close, ends at
today's actual close, and has a U-shaped intraday volatility and volume profile.

So the daily facts are true and the intraday texture is plausible. That is the
right trade for developing at home: the shape of the data is real enough that
code written against it works unchanged against the vendor feed at work.

It is not a market simulator. There is no microstructure, no jumps around the
open, no volume-price correlation, and volatility is constant within a session
apart from the U-shape. Do not calibrate anything on it, and do not report a
number computed from it as research.
"""

from __future__ import annotations

import zlib
from collections.abc import Sequence
from dataclasses import replace
from datetime import time, timedelta

import numpy as np
import pandas as pd

from eos.domain.instruments import InstrumentId
from eos.domain.panels import BarField, BarPanel
from eos.domain.timeframe import DateRange, Frequency
from eos.ports.market_data import Capabilities, MarketDataPort, UnsupportedRequest

_SESSION_OPEN = time(9, 30)
_SESSION_MINUTES = 390
_BAR_MINUTES: dict[Frequency, int] = {
    Frequency.MINUTE_1: 1,
    Frequency.MINUTE_5: 5,
    Frequency.MINUTE_30: 30,
    Frequency.HOUR_1: 60,
}
_SUBSTEPS = 4
"""Sub-steps per bar, so that high/low are not just max/min of open and close."""

_U_SHAPE = 2.0
"""Ratio of open/close volatility to midday. Empirically ~2-3x for US equities."""


class SyntheticIntradayMarketData:
    """Implements `MarketDataPort`. Delegates daily; fabricates intraday."""

    def __init__(
        self,
        daily: MarketDataPort,
        *,
        seed: int = 0,
        vol_scale: float = 1.0,
        vol_window: int = 60,
    ) -> None:
        self._daily = daily
        self._seed = seed
        self._vol_scale = vol_scale
        self._vol_window = vol_window

    @property
    def capabilities(self) -> Capabilities:
        inner = self._daily.capabilities
        return replace(
            inner,
            frequencies=inner.frequencies | frozenset(_BAR_MINUTES),
            fields=inner.fields | {BarField.OPEN, BarField.HIGH, BarField.LOW, BarField.CLOSE},
            max_lookback_days=None,
            point_in_time=False,
        )

    def bars(
        self,
        instruments: Sequence[InstrumentId],
        window: DateRange,
        frequency: Frequency,
        fields: Sequence[BarField] = (BarField.CLOSE,),
    ) -> BarPanel:
        if frequency not in _BAR_MINUTES:
            return self._daily.bars(instruments, window, frequency, fields)

        # One extra week of daily history: the first session needs a prior close
        # to bridge from, and the vol estimate needs a window.
        anchor_window = DateRange(
            start=window.start - timedelta(days=self._vol_window * 2 + 10), end=window.end
        )
        anchors = self._daily.bars(instruments, anchor_window, Frequency.DAILY, [BarField.CLOSE])
        closes = anchors.field(BarField.CLOSE).frame

        first = int(closes.index.searchsorted(pd.Timestamp(window.start)))
        if first == 0:
            raise UnsupportedRequest(f"no daily close before {window.start} to bridge from")

        columns: dict[tuple[InstrumentId, BarField], pd.Series] = {}
        for instrument in instruments:
            ohlcv = self._simulate(instrument, closes[instrument], first, frequency)
            for field in fields:
                if field not in ohlcv:
                    raise UnsupportedRequest(f"synthetic adapter does not produce {field}")
                columns[(instrument, field)] = ohlcv[field]

        frame = pd.DataFrame(columns)
        frame.columns = pd.MultiIndex.from_tuples(list(columns))
        return BarPanel(frame=frame.sort_index(), frequency=frequency)

    def _simulate(
        self, instrument: InstrumentId, closes: pd.Series, first: int, frequency: Frequency
    ) -> dict[BarField, pd.Series]:
        # Seeded off the symbol, so a given name always produces the same path:
        # a flapping fixture is worse than no fixture.
        rng = np.random.default_rng(self._seed ^ zlib.crc32(instrument.symbol.encode()))

        bars_per_day = _SESSION_MINUTES // _BAR_MINUTES[frequency]
        bar_delta = pd.Timedelta(minutes=_BAR_MINUTES[frequency])
        tau, d_tau = _u_shaped_time_grid(bars_per_day * _SUBSTEPS)

        daily_vol = closes.apply(np.log).diff().rolling(self._vol_window).std()

        frames: list[pd.DataFrame] = []
        for i in range(first, len(closes)):
            prev_close, close = closes.iloc[i - 1], closes.iloc[i]
            sigma = daily_vol.iloc[i]
            if not np.isfinite(prev_close) or not np.isfinite(close) or not np.isfinite(sigma):
                continue

            path = _brownian_bridge(
                np.log(prev_close), np.log(close), tau, d_tau, sigma * self._vol_scale, rng
            )
            prices = np.exp(path)

            session = closes.index[i].normalize() + pd.Timedelta(
                hours=_SESSION_OPEN.hour, minutes=_SESSION_OPEN.minute
            )
            stamps = pd.date_range(session + bar_delta, periods=bars_per_day, freq=bar_delta)
            frames.append(_to_ohlcv(prices, stamps, rng))

        if not frames:
            raise UnsupportedRequest(f"no simulable sessions for {instrument}")
        out = pd.concat(frames)
        return {BarField(field): out[field] for field in out.columns}


def _u_shaped_time_grid(n_steps: int) -> tuple[np.ndarray, np.ndarray]:
    """A time change that concentrates variance at the open and the close.

    Rather than scale volatility directly, we warp *time*: the bridge runs on a
    clock that ticks faster near the session boundaries. This keeps the bridge
    exactly pinned at both endpoints, which direct vol scaling would break.
    """
    midpoints = (np.arange(n_steps) + 0.5) / n_steps
    intensity = 1.0 + _U_SHAPE * (2.0 * midpoints - 1.0) ** 2
    tau = np.concatenate([[0.0], np.cumsum(intensity)])
    tau /= tau[-1]
    return tau, np.diff(tau)


def _brownian_bridge(
    start: float,
    end: float,
    tau: np.ndarray,
    d_tau: np.ndarray,
    sigma: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Log-price path pinned at `start` (tau=0) and `end` (tau=1)."""
    increments = np.sqrt(d_tau) * rng.standard_normal(d_tau.size)
    walk = np.concatenate([[0.0], np.cumsum(increments)])
    bridge = walk - tau * walk[-1]
    return (1.0 - tau) * start + tau * end + sigma * bridge


def _to_ohlcv(
    prices: np.ndarray, stamps: pd.DatetimeIndex, rng: np.random.Generator
) -> pd.DataFrame:
    n_bars = len(stamps)
    # prices has n_bars * _SUBSTEPS + 1 points; bar j spans [j*S, (j+1)*S] inclusive.
    windows = np.lib.stride_tricks.sliding_window_view(prices, _SUBSTEPS + 1)[::_SUBSTEPS]
    assert windows.shape[0] == n_bars

    intraday = (np.arange(n_bars) + 0.5) / n_bars
    volume_profile = 1.0 + _U_SHAPE * (2.0 * intraday - 1.0) ** 2
    volume = volume_profile * rng.lognormal(mean=11.0, sigma=0.3, size=n_bars)

    return pd.DataFrame(
        {
            BarField.OPEN: windows[:, 0],
            BarField.HIGH: windows.max(axis=1),
            BarField.LOW: windows.min(axis=1),
            BarField.CLOSE: windows[:, -1],
            BarField.VOLUME: volume.round(),
        },
        index=stamps,
    )
