"""plot_residual_heatmap: thin wrapper that fixes colorscheme='diverge'."""
from __future__ import annotations

from matplotlib.axes import Axes

from eos.analytics.density.empirical.kde2d import KDE2DResult
from eos.viz.density import plot_density_heatmap


def plot_residual_heatmap(
    ax: Axes | None, result: KDE2DResult, *, title: str | None = None,
) -> Axes:
    return plot_density_heatmap(
        ax, result, colorscheme="diverge", contour_levels=None, title=title,
    )
