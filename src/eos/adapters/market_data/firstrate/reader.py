"""Read a single FirstRate Data CSV into a normalised DataFrame."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from eos.adapters.market_data.firstrate.exceptions import FirstRateBadFormat, FirstRateFileMissing

EXPECTED_COLUMNS = ["DateTime", "Open", "High", "Low", "Close", "Volume"]


def read_symbol_csv(path: Path, *, symbol: str, source_tz: str) -> pd.DataFrame:
    _ = symbol  # reserved for future use; API matches Plan A expectations
    if not path.exists():
        raise FirstRateFileMissing(str(path))
    try:
        df = pd.read_csv(path)
    except Exception as e:
        raise FirstRateBadFormat(f"{path}: {e}") from e
    if list(df.columns) != EXPECTED_COLUMNS:
        raise FirstRateBadFormat(
            f"{path}: expected columns {EXPECTED_COLUMNS}, got {list(df.columns)}"
        )
    df["timestamp"] = (
        pd.to_datetime(df["DateTime"]).dt.tz_localize(source_tz).dt.tz_convert("UTC")
    )
    df = df.set_index("timestamp").drop(columns=["DateTime"])
    df.columns = [c.lower() for c in df.columns]
    return df
