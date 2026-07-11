"""Sampling frequency and date ranges."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from enum import StrEnum


class Frequency(StrEnum):
    TICK = "tick"
    SECOND_1 = "1s"
    MINUTE_1 = "1m"
    MINUTE_5 = "5m"
    MINUTE_15 = "15m"
    MINUTE_30 = "30m"
    HOUR_1 = "1h"
    DAILY = "1d"
    WEEKLY = "1w"
    MONTHLY = "1mo"

    @property
    def is_intraday(self) -> bool:
        return self in _INTRADAY

    @property
    def periods_per_year(self) -> float:
        """Annualisation factor. Intraday counts trading periods, not wall-clock."""
        try:
            return _PERIODS_PER_YEAR[self]
        except KeyError:
            raise ValueError(f"{self} has no fixed period count") from None

    @property
    def pandas_offset(self) -> str:
        """The pandas offset alias for resampling — e.g. ``"5min"``, ``"1D"``.

        TICK has no fixed cadence and so no offset. Used by `analytics.resample`
        and by adapters that downsample stored bars.
        """
        try:
            return _PANDAS_OFFSET[self]
        except KeyError:
            raise ValueError(f"{self} has no pandas offset alias") from None


_INTRADAY = frozenset(
    {
        Frequency.TICK,
        Frequency.SECOND_1,
        Frequency.MINUTE_1,
        Frequency.MINUTE_5,
        Frequency.MINUTE_15,
        Frequency.MINUTE_30,
        Frequency.HOUR_1,
    }
)

_TRADING_DAYS = 252.0
_MINUTES_PER_SESSION = 390.0  # US cash equities

_PERIODS_PER_YEAR: dict[Frequency, float] = {
    Frequency.SECOND_1: _TRADING_DAYS * _MINUTES_PER_SESSION * 60,
    Frequency.MINUTE_1: _TRADING_DAYS * _MINUTES_PER_SESSION,
    Frequency.MINUTE_5: _TRADING_DAYS * _MINUTES_PER_SESSION / 5,
    Frequency.MINUTE_15: _TRADING_DAYS * _MINUTES_PER_SESSION / 15,
    Frequency.MINUTE_30: _TRADING_DAYS * _MINUTES_PER_SESSION / 30,
    Frequency.HOUR_1: _TRADING_DAYS * 6.5,
    Frequency.DAILY: _TRADING_DAYS,
    Frequency.WEEKLY: 52.0,
    Frequency.MONTHLY: 12.0,
}

_PANDAS_OFFSET: dict[Frequency, str] = {
    Frequency.SECOND_1: "1s",
    Frequency.MINUTE_1: "1min",
    Frequency.MINUTE_5: "5min",
    Frequency.MINUTE_15: "15min",
    Frequency.MINUTE_30: "30min",
    Frequency.HOUR_1: "1h",
    Frequency.DAILY: "1D",
    Frequency.WEEKLY: "1W",
    Frequency.MONTHLY: "1MS",
}


@dataclass(frozen=True, slots=True)
class DateRange:
    """Half-open [start, end). Half-open composes: adjacent ranges never double-count."""

    start: date
    end: date

    def __post_init__(self) -> None:
        if self.start >= self.end:
            raise ValueError(f"empty or inverted range: {self.start} >= {self.end}")

    def __contains__(self, day: date) -> bool:
        return self.start <= day < self.end

    @property
    def days(self) -> int:
        return (self.end - self.start).days
