"""Refresh-time alignment for multivariate realized kernel inputs.

For irregular timestamps, emits a synchronised series at times when every
instrument has had at least one observation since the previous emit. The
emitted row carries the most-recent-observed value per column (forward-fill
within the window since the last emit) so that asynchronous tick data still
produces a usable per-asset price/return at every refresh time.

For already-aligned bar data with no missing values this is a no-op:
every row is fully observed, so every row is also a refresh time.
"""
from __future__ import annotations

import math

import pandas as pd


def refresh_time_align(returns: pd.DataFrame) -> pd.DataFrame:
    """Return rows at refresh times (BNHLS 2011).

    Refresh times are timestamps t_1 < t_2 < ... such that every column has
    at least one non-NaN observation in (t_{i-1}, t_i] (with t_0 = -inf).
    Each emitted row carries the most-recent non-NaN value per column at
    that refresh time.
    """
    index = returns.index
    if len(returns) > 0 and not (isinstance(index, pd.DatetimeIndex) and index.tz is not None):
        raise ValueError("returns index must be tz-aware")

    if returns.empty:
        return returns

    n_cols = returns.shape[1]
    last_value: list[float] = [math.nan] * n_cols
    seen_since_last_emit: set[int] = set()
    keep_indices: list[int] = []
    rows: list[list[float]] = []

    for i in range(len(returns)):
        row = returns.iloc[i]
        for j in range(n_cols):
            value = row.iloc[j]
            if not pd.isna(value):
                last_value[j] = float(value)
                seen_since_last_emit.add(j)
        if len(seen_since_last_emit) == n_cols:
            keep_indices.append(i)
            rows.append(list(last_value))
            seen_since_last_emit = set()

    if not keep_indices:
        return returns.iloc[:0]

    # Fast path: every input row was emitted with no forward-fill needed
    # (i.e., aligned data with no NaN). Return the original frame so the
    # caller sees an exact pass-through, including index freq metadata.
    if len(keep_indices) == len(returns) and not returns.isna().any().any():
        return returns

    return pd.DataFrame(
        rows,
        index=returns.index[keep_indices],
        columns=returns.columns,
    )
