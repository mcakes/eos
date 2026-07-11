"""Factor model result types."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from eos.domain.instruments import InstrumentId
from eos.domain.timeframe import Frequency


@dataclass(frozen=True)
class FactorReturns:
    """Time series of factor returns. Columns are factor *names*, not instruments —
    a factor may be a traded proxy, a PCA component, or a macro surprise."""

    frame: pd.DataFrame
    frequency: Frequency

    def __post_init__(self) -> None:
        if not isinstance(self.frame.index, pd.DatetimeIndex):
            raise TypeError("FactorReturns index must be a DatetimeIndex")
        object.__setattr__(self, "frame", self.frame.sort_index().astype("float64"))

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(self.frame.columns)


@dataclass(frozen=True)
class Exposures:
    """Betas of one target on a factor set, plus the fit diagnostics needed to
    judge whether an attribution built on them means anything."""

    target: InstrumentId
    betas: pd.Series
    alpha: float
    r_squared: float
    residual_vol: float
    """Per-period std of the fit residual — the yardstick for 'is today unusual'."""
    n_obs: int
    half_life: int | None

    def __post_init__(self) -> None:
        if self.residual_vol <= 0:
            raise ValueError("residual_vol must be positive")


@dataclass(frozen=True)
class Attribution:
    """A single period's move, decomposed."""

    target: InstrumentId
    as_of: pd.Timestamp
    total_return: float
    contributions: pd.Series
    """Factor name -> beta_k * f_k,t, in the same units as `total_return`."""
    residual: float
    residual_z: float
    """Residual in units of its own historical vol. |z| > 2 means the factors
    did not explain this move; that is the interesting case, not a failure."""
    factor_z: pd.Series
    """Each factor's own move, in units of its historical vol — separates
    'big factor move, normal beta' from 'normal factor move, big beta'."""
    exposures: Exposures

    @property
    def explained(self) -> float:
        return float(self.contributions.sum())

    def to_frame(self) -> pd.DataFrame:
        """Ordered by absolute contribution — the reading order a human wants."""
        df = pd.DataFrame(
            {
                "contribution_bp": self.contributions * 1e4,
                "beta": self.exposures.betas,
                "factor_move_z": self.factor_z,
            }
        )
        df = df.reindex(df["contribution_bp"].abs().sort_values(ascending=False).index)
        df.loc["residual"] = [self.residual * 1e4, float("nan"), self.residual_z]
        df.loc["total"] = [self.total_return * 1e4, float("nan"), float("nan")]
        return df
