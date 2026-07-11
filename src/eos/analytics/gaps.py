"""Diagnostic: missing-bar counts per instrument in a panel.

A wide panel always has ragged coverage, and covariance/PCA estimation is
sensitive to it. This reports where the holes are — total missing and the
longest consecutive run — so a caller can decide what to drop before estimating.
The panel is the source of truth for the bars expected (`expected_bars =
len(panel)`); no trading-calendar reconstruction is attempted.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import cast

import numpy as np

from eos.domain.instruments import InstrumentId
from eos.domain.panels import Panel


@dataclass(frozen=True)
class GapReport:
    instrument: InstrumentId
    expected_bars: int
    missing_bars: int
    longest_gap_bars: int


def _longest_run_of_true(mask: np.ndarray) -> int:
    if not mask.any():
        return 0
    longest = current = 0
    for v in mask:
        if v:
            current += 1
            longest = max(longest, current)
        else:
            current = 0
    return longest


def report_gaps(panel: Panel) -> list[GapReport]:
    """One `GapReport` per instrument column, from its NaN mask."""
    frame = panel.frame
    expected = len(frame)
    reports: list[GapReport] = []
    for col in frame.columns:
        mask = frame[col].isna().to_numpy()
        reports.append(
            GapReport(
                instrument=cast("InstrumentId", col),
                expected_bars=expected,
                missing_bars=int(mask.sum()),
                longest_gap_bars=_longest_run_of_true(mask),
            )
        )
    return reports
