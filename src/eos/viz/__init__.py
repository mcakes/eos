"""Matplotlib plotters for joint-density diagnostics.

All plotters take `ax: matplotlib.axes.Axes | None` and return the
same `Axes`. They never call `plt.show()` or `plt.savefig()`.
"""
from eos.viz.density import plot_density_heatmap
from eos.viz.residual import plot_residual_heatmap
from eos.viz.scatter import plot_return_scatter
from eos.viz.tail import plot_tail_dependence

__all__ = [
    "plot_density_heatmap",
    "plot_residual_heatmap",
    "plot_return_scatter",
    "plot_tail_dependence",
]
