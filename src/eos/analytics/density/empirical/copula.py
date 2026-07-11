"""Empirical copula via rank-PIT + 2-D Gaussian KDE on the unit square."""
from __future__ import annotations

import numpy as np
from scipy.stats import gaussian_kde, rankdata

from eos.analytics.density.empirical.kde2d import (
    KDE2DResult,
    _evaluate_gkde_on_grid,
    _validate_pair,
)


def _mid_rank_pit(values: np.ndarray) -> np.ndarray:
    n = values.size
    ranks = rankdata(values, method="average")
    return (ranks - 0.5) / n


def empirical_copula(
    x: np.ndarray, y: np.ndarray, *,
    gridsize: int = 48,
    bw_scale: float = 1.2,
) -> KDE2DResult:
    """Estimate the empirical copula density on the unit square.

    Applies the mid-rank PIT ``u_i = (rank(x_i) - 0.5) / n`` to each leg
    (mapping to ``(0, 1)``) and then a 2-D Gaussian KDE over the
    transformed data, evaluated on a uniform grid of ``[0, 1]²``.

    Args:
        x, y: 1-D arrays of paired observations. Same length, no NaN/inf,
            non-zero variance.
        gridsize: number of cells per dimension; output grid is
            ``gridsize × gridsize``.
        bw_scale: multiplier on scipy's Scott-rule bandwidth. Defaults to
            ``1.2`` — slightly wider than the ``kde2d`` default — to
            counter the bounded-support edge bias.

    Returns:
        ``KDE2DResult`` whose ``grid[i, j]`` is the estimated copula
        density ``c(u, v)`` at ``(x_edges[i], y_edges[j])``, with both
        edge arrays spanning exactly ``[0, 1]``.
    """
    if gridsize < 4:
        raise ValueError(f"gridsize must be >= 4; got {gridsize}")
    if bw_scale <= 0.0:
        raise ValueError(f"bw_scale must be positive; got {bw_scale}")
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    _validate_pair(x, y)

    u = _mid_rank_pit(x)
    v = _mid_rank_pit(y)

    x_edges = np.linspace(0.0, 1.0, gridsize)
    y_edges = np.linspace(0.0, 1.0, gridsize)

    gkde = gaussian_kde(np.vstack([u, v]))
    gkde.set_bandwidth(bw_method=gkde.factor * bw_scale)
    grid = _evaluate_gkde_on_grid(gkde, x_edges, y_edges)
    bw = (float(gkde.factor * u.std()), float(gkde.factor * v.std()))

    return KDE2DResult(
        grid=grid, x_edges=x_edges, y_edges=y_edges,
        bandwidth=bw, n_obs=int(x.size),
    )
