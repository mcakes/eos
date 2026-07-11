"""Comparing factor models across windows, without gauge artefacts.

You cannot compare two PCA fits by comparing their eigenvectors. An eigenvector
is defined only up to sign, and when two eigenvalues are close, only up to an
arbitrary rotation within the plane they span. Subtract one loading matrix from
another across rolling windows and you will measure instability that is entirely
an artefact of that indeterminacy — the factor model may not have moved at all.

What is well defined is the *subspace* the loadings span. The principal angles
between two subspaces are invariant to any change of basis within either, which
is exactly the invariance the ambiguity demands. Everything here is built on them.

This module is the falsifiability layer. Nothing downstream — no rotation, no
sparsification, no claim that "the factor structure shifted in March" — means
anything until you can say how much of the change survives a gauge transformation.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import pairwise
from typing import cast

import numpy as np
import pandas as pd
from scipy.linalg import orthogonal_procrustes, subspace_angles

from eos.analytics.factor_models.statistical import fit_pca
from eos.domain.panels import ReturnPanel


def principal_angles(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Angles in radians between the column spaces of `a` and `b`, ascending.

    Zero means the subspaces coincide along that direction; pi/2 means they are
    orthogonal along it. The number of angles is min(rank(a), rank(b)).
    """
    if a.shape[0] != b.shape[0]:
        raise ValueError(f"subspaces live in different ambient dimensions: {a.shape}, {b.shape}")
    return np.sort(subspace_angles(a, b))


def grassmann_distance(a: np.ndarray, b: np.ndarray) -> float:
    """Geodesic distance on the Grassmann manifold: the L2 norm of the angles.

    A single number for "how far apart are these two factor models", which unlike
    any norm on the loadings themselves is invariant to sign flips and rotations.
    """
    return float(np.linalg.norm(principal_angles(a, b)))


def subspace_overlap(a: np.ndarray, b: np.ndarray) -> float:
    """Mean squared cosine of the principal angles, in [0, 1].

    1.0 is the same subspace, 0.0 is completely orthogonal. Easier to read than
    the distance and directly comparable to the eigenvector overlap in
    `selection.spike_diagnostic`, which measures the same quantity for K = 1.
    """
    return float(np.mean(np.cos(principal_angles(a, b)) ** 2))


def align_signs(loadings: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """Flip each column's sign to agree with the reference. Cheapest possible fix.

    Use when the components are individually meaningful and you only want to stop
    them flipping between refits. Does nothing about rotation among near-degenerate
    components — for that you need `align_rotation`, and for measurement you should
    not be aligning at all, you should be measuring angles.
    """
    signs = np.sign(np.sum(loadings * reference, axis=0))
    signs[signs == 0] = 1.0
    return loadings * signs


def align_rotation(loadings: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """Orthogonal Procrustes: rotate `loadings` within its own span to best match.

    Minimises ||loadings @ R - reference||_F over orthogonal R. This is the honest
    way to plot a factor's loadings through time: it removes the gauge freedom
    rather than pretending it does not exist.

    It cannot manufacture agreement. If the subspaces genuinely differ, the
    residual after rotation is real, and `grassmann_distance` quantifies exactly
    how much of it no rotation can remove.
    """
    rotation, _ = orthogonal_procrustes(loadings, reference)
    return loadings @ rotation


@dataclass(frozen=True)
class SubspaceStability:
    """Window-over-window movement of the top-K factor subspace."""

    frame: pd.DataFrame
    n_factors: int
    window: int

    @property
    def median_overlap(self) -> float:
        return float(self.frame["overlap"].median())

    @property
    def worst(self) -> pd.Series:
        return cast("pd.Series", self.frame.loc[self.frame["overlap"].idxmin()])


def rolling_subspace_stability(
    returns: ReturnPanel,
    *,
    n_factors: int = 3,
    window: int = 252,
    step: int = 21,
    standardise: bool = True,
) -> SubspaceStability:
    """Fit PCA on rolling windows and measure how far the factor subspace moves.

    Compares each window against the immediately preceding one, so a large value
    is a *change*, not a level. The universe is fixed up front to the columns
    present throughout — otherwise a name entering the panel changes the ambient
    dimension and the angles are between subspaces of different spaces.

    Interpretation: `overlap` near 1 means the factor structure is stable and a
    single global PCA is defensible. Persistently low overlap means it is not,
    and no amount of care in a full-sample estimate will fix that — it means the
    thing you are estimating does not exist as a constant.
    """
    complete = returns.frame.dropna(axis=1, how="any")
    if complete.shape[1] < n_factors:
        raise ValueError(f"{complete.shape[1]} complete columns, need {n_factors}")
    if len(complete) < 2 * window:
        raise ValueError(f"{len(complete)} observations, need at least {2 * window}")

    starts = range(0, len(complete) - window + 1, step)
    fits: list[tuple[pd.Timestamp, np.ndarray]] = []
    for start in starts:
        chunk = complete.iloc[start : start + window]
        model = fit_pca(
            ReturnPanel(frame=chunk, frequency=returns.frequency, kind=returns.kind),
            n_factors=n_factors,
            standardise=standardise,
        )
        fits.append((chunk.index[-1], model.loadings.to_numpy()))

    rows = []
    for (_, previous), (as_of, current) in pairwise(fits):
        angles = principal_angles(current, previous)
        rows.append(
            {
                "as_of": as_of,
                "overlap": float(np.mean(np.cos(angles) ** 2)),
                "grassmann": float(np.linalg.norm(angles)),
                "max_angle_deg": float(np.degrees(angles[-1])),
            }
        )

    return SubspaceStability(
        frame=pd.DataFrame(rows).set_index("as_of"), n_factors=n_factors, window=window
    )
