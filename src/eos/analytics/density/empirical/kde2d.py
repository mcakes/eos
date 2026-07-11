"""2-D Gaussian KDE backed by scipy.stats.gaussian_kde."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.stats import gaussian_kde


@dataclass(frozen=True)
class KDE2DResult:
    grid: np.ndarray
    x_edges: np.ndarray
    y_edges: np.ndarray
    bandwidth: tuple[float, float]
    n_obs: int


def _validate_pair(x: np.ndarray, y: np.ndarray) -> None:
    if x.shape != y.shape:
        raise ValueError(
            f"x and y must have the same length; got {x.shape} and {y.shape}"
        )
    if x.ndim != 1:
        raise ValueError(f"x and y must be 1-D; got ndim={x.ndim}")
    if x.size < 2:
        raise ValueError(f"need at least 2 observations; got {x.size}")
    if not (np.isfinite(x).all() and np.isfinite(y).all()):
        raise ValueError("x and y must be finite (no NaN or inf)")
    if float(x.std()) == 0.0 or float(y.std()) == 0.0:
        raise ValueError("x and y must have non-zero variance (constant series)")


def _evaluate_gkde_on_grid(
    gkde: gaussian_kde, x_edges: np.ndarray, y_edges: np.ndarray,
) -> np.ndarray:
    xx, yy = np.meshgrid(x_edges, y_edges, indexing="ij")
    points = np.vstack([xx.ravel(), yy.ravel()])
    values = gkde(points)
    return values.reshape(x_edges.size, y_edges.size)


def kde2d(
    x: np.ndarray, y: np.ndarray, *,
    gridsize: int = 64,
    bw_scale: float = 1.0,
    pad_sigmas: float = 3.5,
) -> KDE2DResult:
    """Estimate the joint density f(x, y) on a regular grid via 2-D Gaussian KDE.

    Args:
        x, y: 1-D arrays of paired observations. Same length, no NaN/inf,
            non-zero variance.
        gridsize: number of cells per dimension; output grid is
            ``gridsize × gridsize``.
        bw_scale: multiplier on scipy's Scott-rule bandwidth. ``1.0`` is
            Scott; larger values smooth more.
        pad_sigmas: grid extends ``mean ± pad_sigmas * std`` per dimension.

    Returns:
        ``KDE2DResult`` whose ``grid[i, j]`` is the estimated density at
        ``(x_edges[i], y_edges[j])``. Edges are cell centres (not bin
        boundaries). ``grid.sum() * dx * dy`` integrates to ~1 over the
        padded support.
    """
    if gridsize < 4:
        raise ValueError(f"gridsize must be >= 4; got {gridsize}")
    if bw_scale <= 0.0:
        raise ValueError(f"bw_scale must be positive; got {bw_scale}")
    if pad_sigmas <= 0.0:
        raise ValueError(f"pad_sigmas must be positive; got {pad_sigmas}")
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    _validate_pair(x, y)

    mx, my = float(x.mean()), float(y.mean())
    sx, sy = float(x.std()), float(y.std())
    x_edges = np.linspace(mx - pad_sigmas * sx, mx + pad_sigmas * sx, gridsize)
    y_edges = np.linspace(my - pad_sigmas * sy, my + pad_sigmas * sy, gridsize)

    gkde = gaussian_kde(np.vstack([x, y]))
    gkde.set_bandwidth(bw_method=gkde.factor * bw_scale)
    grid = _evaluate_gkde_on_grid(gkde, x_edges, y_edges)
    bw = (float(gkde.factor * sx), float(gkde.factor * sy))

    return KDE2DResult(
        grid=grid, x_edges=x_edges, y_edges=y_edges,
        bandwidth=bw, n_obs=int(x.size),
    )
