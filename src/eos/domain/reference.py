"""Reference-data value objects: things that describe the market's structure
rather than its prices.

Point-in-time membership and weights are the kind of fact free data sources get
wrong (they restate), so — like `CorrelationMatrix` carrying its `n_obs` — an
`IndexComposition` carries the `as_of` date it was true on. Nothing downstream
has to trust that a weight frame is current; it says so.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class IndexComposition:
    """Constituent weights for one or more indices, as of a date.

    `weights` is indexed by constituent instruments (rows) with one column per
    index instrument; non-members are 0, and each index column sums to 1. This
    is the `W` in the bottom-up aggregation `Σ_index = Wᵀ Σ_constituents W`.
    """

    weights: pd.DataFrame
    as_of: date

    def __post_init__(self) -> None:
        weights = self.weights
        bad_rows = [i for i in weights.index if not isinstance(i, str)]
        if bad_rows:
            raise TypeError(f"constituent labels must be str symbols, got {bad_rows[:3]}")
        bad_cols = [c for c in weights.columns if not isinstance(c, str)]
        if bad_cols:
            raise TypeError(f"index labels must be str symbols, got {bad_cols[:3]}")
        if weights.empty:
            raise ValueError("IndexComposition weights must be non-empty")
        sums = weights.to_numpy().sum(axis=0)
        if not np.allclose(sums, 1.0, atol=1e-6):
            offenders = [str(c) for c, s in zip(weights.columns, sums, strict=True)
                         if abs(s - 1.0) > 1e-6]
            raise ValueError(f"index weight columns must sum to 1.0; offenders: {offenders[:3]}")
        object.__setattr__(self, "weights", weights.astype("float64"))

    @property
    def constituents(self) -> tuple[str, ...]:
        return tuple(self.weights.index.tolist())

    @property
    def indices(self) -> tuple[str, ...]:
        return tuple(self.weights.columns.tolist())
