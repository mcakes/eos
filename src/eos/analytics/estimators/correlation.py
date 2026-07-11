"""Correlation estimators robust to the tails that returns actually have.

Pearson correlation is a second-moment estimator, and its efficiency collapses
when the fourth moment is large — which for daily equity returns it always is.
A single crash day can move a pairwise correlation by more than a year of
ordinary trading.

Rank correlations do not care. Under an elliptical distribution (equivalently, a
Gaussian copula with arbitrary marginals) both Kendall's tau and Spearman's rho
map back to the Pearson correlation of the underlying Gaussian, exactly:

    rho = sin(pi * tau / 2)          Kendall
    rho = 2 * sin(pi * rho_s / 6)    Spearman

So you get a Pearson-interpretable matrix, suitable for PCA, estimated by a
statistic that is invariant to any monotone transform of the marginals.

The catch: those transforms are applied element-wise, and an element-wise
function of a positive semidefinite matrix need not be positive semidefinite.
The result must be projected back onto the correlation manifold before anyone
takes its eigenvalues seriously.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from eos.domain.matrices import CorrelationMatrix, CorrelationMethod
from eos.domain.panels import ReturnPanel


def correlation(
    returns: ReturnPanel,
    method: CorrelationMethod = CorrelationMethod.SPEARMAN,
    *,
    ensure_psd: bool = True,
    min_obs: int = 30,
) -> CorrelationMatrix:
    """Estimate a correlation matrix from complete observations.

    Rows with any missing value are dropped. Pairwise-complete estimation gives a
    matrix whose entries come from different samples, which is a reliable way to
    produce something non-positive-semidefinite and a headache to explain.

    Defaults to Spearman: nearly as robust as Kendall and dramatically cheaper
    (ranks then Pearson, rather than O(N^2 T log T) pair counting).
    """
    frame = returns.frame.dropna(axis=0, how="any")
    if len(frame) < min_obs:
        raise ValueError(f"{len(frame)} complete observations, need {min_obs}")

    raw = frame.corr(method=method.value)
    # `.to_numpy()` can hand back a read-only view onto the frame's block manager;
    # every branch below writes to the diagonal, so take ownership up front.
    estimate = np.array(raw.to_numpy(), dtype=float, copy=True)

    if method is CorrelationMethod.KENDALL:
        values = np.sin(np.pi * estimate / 2.0)
    elif method is CorrelationMethod.SPEARMAN:
        values = 2.0 * np.sin(np.pi * estimate / 6.0)
    else:
        values = estimate

    np.fill_diagonal(values, 1.0)

    if ensure_psd and method is not CorrelationMethod.PEARSON:
        values = nearest_correlation(values)

    return CorrelationMatrix(
        frame=pd.DataFrame(values, index=raw.index, columns=raw.columns),
        n_obs=len(frame),
        method=method,
    )


def nearest_correlation(
    matrix: np.ndarray, *, max_iter: int = 200, tol: float = 1e-10
) -> np.ndarray:
    """Nearest positive-semidefinite unit-diagonal matrix, in Frobenius norm.

    Higham's alternating projection between the PSD cone and the unit-diagonal
    affine set, with Dykstra's correction — without the correction the iteration
    converges to a feasible point that is not the nearest one.

    A final projection-and-rescale guarantees both properties exactly, rather
    than to within whatever tolerance the loop happened to reach.
    """
    a = np.asarray(matrix, dtype=float)
    a = (a + a.T) / 2.0

    y = a.copy()
    correction = np.zeros_like(a)

    for _ in range(max_iter):
        residual = y - correction
        projected = _project_psd(residual)
        correction = projected - residual

        previous = y
        y = projected.copy()
        np.fill_diagonal(y, 1.0)

        if np.max(np.abs(y - previous)) < tol:
            break

    # Exact feasibility: clip once more, then rescale to a unit diagonal. Rescaling
    # by a positive diagonal preserves positive semidefiniteness, so both hold.
    y = _project_psd(y, floor=1e-12)
    scale = np.sqrt(np.diag(y))
    return y / np.outer(scale, scale)


def _project_psd(matrix: np.ndarray, *, floor: float = 0.0) -> np.ndarray:
    symmetric = (matrix + matrix.T) / 2.0
    values, vectors = np.linalg.eigh(symmetric)
    return (vectors * np.clip(values, floor, None)) @ vectors.T
