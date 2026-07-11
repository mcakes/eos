"""Correlation matrices, with their provenance attached.

A correlation matrix estimated from 60 observations of 500 assets and one
estimated from 5,000 observations of 20 assets are different objects, and almost
every question worth asking about a factor model depends on which you are holding.
`n_obs` therefore travels with the matrix, and `q = N/T` is a property rather
than something the caller is trusted to recompute.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from functools import cached_property
from typing import cast

import numpy as np
import pandas as pd

from eos.domain.instruments import InstrumentId


class CorrelationMethod(StrEnum):
    PEARSON = "pearson"
    SPEARMAN = "spearman"
    KENDALL = "kendall"


@dataclass(frozen=True)
class CorrelationMatrix:
    frame: pd.DataFrame
    n_obs: int
    method: CorrelationMethod

    def __post_init__(self) -> None:
        frame = self.frame
        if frame.shape[0] != frame.shape[1]:
            raise ValueError(f"correlation matrix must be square, got {frame.shape}")
        if not frame.index.equals(frame.columns):
            raise ValueError("correlation matrix index and columns must match")
        bad = [c for c in frame.columns if not isinstance(c, InstrumentId)]
        if bad:
            raise TypeError(f"correlation labels must be InstrumentId, got {bad[:3]}")

        values = frame.to_numpy()
        if not np.allclose(values, values.T, atol=1e-10):
            raise ValueError("correlation matrix is not symmetric")
        if not np.allclose(np.diag(values), 1.0, atol=1e-8):
            raise ValueError("correlation matrix does not have a unit diagonal")
        if self.n_obs <= 0:
            raise ValueError("n_obs must be positive")

    @property
    def n_assets(self) -> int:
        return self.frame.shape[0]

    @property
    def q(self) -> float:
        """N/T. The single number that governs how much of the spectrum is noise."""
        return self.n_assets / self.n_obs

    @property
    def instruments(self) -> tuple[InstrumentId, ...]:
        return tuple(cast("list[InstrumentId]", self.frame.columns.tolist()))

    @cached_property
    def eigenvalues(self) -> np.ndarray:
        """Descending. Sums to `n_assets`, since the diagonal is unit."""
        return np.sort(np.linalg.eigvalsh(self.frame.to_numpy()))[::-1]

    @cached_property
    def eigenvectors(self) -> pd.DataFrame:
        """Columns ordered to match `eigenvalues`, signed so each loads net-positive."""
        values, vectors = np.linalg.eigh(self.frame.to_numpy())
        order = np.argsort(values)[::-1]
        vectors = vectors[:, order]
        signs = np.where(vectors.sum(axis=0) < 0, -1.0, 1.0)
        return pd.DataFrame(
            vectors * signs,
            index=self.frame.index,
            columns=[f"PC{i + 1}" for i in range(self.n_assets)],
        )

    @property
    def min_eigenvalue(self) -> float:
        return float(self.eigenvalues[-1])

    @property
    def is_positive_semidefinite(self) -> bool:
        return self.min_eigenvalue > -1e-10

    @property
    def condition_number(self) -> float:
        smallest = self.min_eigenvalue
        return float("inf") if smallest <= 0 else float(self.eigenvalues[0] / smallest)


@dataclass(frozen=True)
class CovarianceMatrix:
    """A covariance matrix with its observation count attached.

    The covariance analogue of `CorrelationMatrix`: the clean, validated result
    that estimators return, distinct from the fit objects that carry model state.
    Unlike a correlation matrix it has neither a unit diagonal nor a `method` — a
    covariance is a covariance, however it was estimated. It is *not* required to
    be positive semidefinite: a filtered one-step forecast can drift marginally
    non-PD, and refusing to represent that would hide it. Ask `min_eigenvalue`.
    """

    frame: pd.DataFrame
    n_obs: int

    def __post_init__(self) -> None:
        frame = self.frame
        if frame.shape[0] != frame.shape[1]:
            raise ValueError(f"covariance matrix must be square, got {frame.shape}")
        if not frame.index.equals(frame.columns):
            raise ValueError("covariance matrix index and columns must match")
        bad = [c for c in frame.columns if not isinstance(c, InstrumentId)]
        if bad:
            raise TypeError(f"covariance labels must be InstrumentId, got {bad[:3]}")

        values = frame.to_numpy()
        if not np.allclose(values, values.T, atol=1e-10):
            raise ValueError("covariance matrix is not symmetric")
        if (np.diag(values) < -1e-12).any():
            raise ValueError("covariance matrix has a negative variance on the diagonal")
        if self.n_obs <= 0:
            raise ValueError("n_obs must be positive")

    @property
    def n_assets(self) -> int:
        return self.frame.shape[0]

    @property
    def q(self) -> float:
        """N/T."""
        return self.n_assets / self.n_obs

    @property
    def instruments(self) -> tuple[InstrumentId, ...]:
        return tuple(cast("list[InstrumentId]", self.frame.columns.tolist()))

    @property
    def variances(self) -> pd.Series:
        return pd.Series(np.diag(self.frame.to_numpy()), index=self.frame.index)

    @property
    def volatilities(self) -> pd.Series:
        return np.sqrt(self.variances)

    @cached_property
    def eigenvalues(self) -> np.ndarray:
        """Descending."""
        return np.sort(np.linalg.eigvalsh(self.frame.to_numpy()))[::-1]

    @cached_property
    def eigenvectors(self) -> pd.DataFrame:
        """Columns ordered to match `eigenvalues`, signed so each loads net-positive."""
        values, vectors = np.linalg.eigh(self.frame.to_numpy())
        order = np.argsort(values)[::-1]
        vectors = vectors[:, order]
        signs = np.where(vectors.sum(axis=0) < 0, -1.0, 1.0)
        return pd.DataFrame(
            vectors * signs,
            index=self.frame.index,
            columns=[f"PC{i + 1}" for i in range(self.n_assets)],
        )

    @property
    def min_eigenvalue(self) -> float:
        return float(self.eigenvalues[-1])

    @property
    def is_positive_semidefinite(self) -> bool:
        return self.min_eigenvalue > -1e-10

    @property
    def condition_number(self) -> float:
        smallest = self.min_eigenvalue
        return float("inf") if smallest <= 0 else float(self.eigenvalues[0] / smallest)

    def to_correlation(self) -> CorrelationMatrix:
        """Normalise to the implied (Pearson-sense, i.e. linear) correlation.

        `D^{-1/2} Σ D^{-1/2}`, diagonal pinned to unity. Labelled `PEARSON`
        because normalising a linear covariance *is* the linear correlation; a
        model-implied covariance (shrinkage, DCC) simply inherits that label.
        """
        values = self.frame.to_numpy()
        std = np.sqrt(np.diag(values))
        outer = np.outer(std, std)
        with np.errstate(invalid="ignore", divide="ignore"):
            corr = np.divide(values, outer)
        np.fill_diagonal(corr, 1.0)
        return CorrelationMatrix(
            frame=pd.DataFrame(corr, index=self.frame.index, columns=self.frame.columns),
            n_obs=self.n_obs,
            method=CorrelationMethod.PEARSON,
        )
