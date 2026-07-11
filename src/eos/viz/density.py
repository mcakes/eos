"""plot_density_heatmap: matplotlib heatmap of a KDE2DResult."""
from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes

from eos.analytics.density.empirical.kde2d import KDE2DResult
from eos.viz._palette import colormap_for


def plot_density_heatmap(
    ax: Axes | None,
    result: KDE2DResult,
    *,
    colorscheme: Literal["thermal", "ocean", "diverge"] = "thermal",
    contour_levels: Sequence[float] | None = (0.1, 0.25, 0.5, 0.75, 0.9),
    title: str | None = None,
    gamma: float = 0.6,
) -> Axes:
    if ax is None:
        _, ax = plt.subplots()

    cmap = colormap_for(colorscheme)
    grid = np.asarray(result.grid)
    x_edges = np.asarray(result.x_edges)
    y_edges = np.asarray(result.y_edges)
    extent = (
        float(x_edges[0]), float(x_edges[-1]),
        float(y_edges[0]), float(y_edges[-1]),
    )

    if colorscheme == "diverge":
        vmax = float(np.abs(grid).max()) or 1.0
        display = grid
        vmin = -vmax
    else:
        peak = float(grid.max()) or 1.0
        display = np.power(np.clip(grid / peak, 0.0, 1.0), gamma)
        vmin, vmax = 0.0, 1.0

    ax.imshow(
        display.T,
        origin="lower", extent=extent, aspect="auto",
        cmap=cmap, vmin=vmin, vmax=vmax,
    )

    if contour_levels and colorscheme != "diverge":
        peak = float(grid.max()) or 1.0
        levels = [float(lvl) * peak for lvl in contour_levels]
        xx, yy = np.meshgrid(x_edges, y_edges, indexing="ij")
        ax.contour(
            xx, yy, grid, levels=levels,
            colors="white", linewidths=0.5, alpha=0.4,
        )

    if title is not None:
        ax.set_title(title)
    return ax
