"""Downsample price and return panels to a coarser frequency.

Prices resample by *last* within each bar; log returns by *summation* (which is
why only `ReturnKind.LOG` is accepted — summing simple or standardised returns is
meaningless). `min_count=1` keeps an empty bar as NaN rather than a fabricated
zero, preserving eos's no-imputation stance.
"""

from __future__ import annotations

import pandas as pd

from eos.domain.panels import PricePanel, ReturnKind, ReturnPanel
from eos.domain.timeframe import Frequency


def _check_coarser(frame: pd.DataFrame, target: Frequency) -> None:
    if len(frame) < 2:
        return
    source_spacing = frame.index[1] - frame.index[0]
    try:
        target_td = pd.Timedelta(target.pandas_offset)
    except (ValueError, TypeError):
        return  # non-fixed offset (weekly/monthly) — skip the numeric guard
    if target_td < source_spacing:
        raise ValueError(
            f"target {target} must be coarser than or equal to source spacing "
            f"{source_spacing}"
        )


def resample_prices(prices: PricePanel, target: Frequency) -> PricePanel:
    """Resample to `target` via last() within each bar."""
    _check_coarser(prices.frame, target)
    frame = (
        prices.frame.resample(target.pandas_offset, label="left", closed="left")
        .last()
        .dropna(how="all")
    )
    return PricePanel(frame=frame, frequency=target)


def resample_returns(returns: ReturnPanel, target: Frequency) -> ReturnPanel:
    """Aggregate log returns within each target bar by summation."""
    if returns.kind is not ReturnKind.LOG:
        raise ValueError(
            f"resample_returns sums returns, which is only valid for log returns; "
            f"got {returns.kind}"
        )
    _check_coarser(returns.frame, target)
    frame = (
        returns.frame.resample(target.pandas_offset, label="left", closed="left")
        .sum(min_count=1)
        .dropna(how="all")
    )
    return ReturnPanel(frame=frame, frequency=target, kind=ReturnKind.LOG)
