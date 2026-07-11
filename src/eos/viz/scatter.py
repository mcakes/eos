"""plot_return_scatter: scatter of two return series, optionally coloured by regime."""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes

_DEFAULT_COLOR = "#22d3ee"


def plot_return_scatter(
    ax: Axes | None,
    x: np.ndarray, y: np.ndarray,
    *,
    regimes: np.ndarray | None = None,
    regime_palette: dict[int, str] | None = None,
    point_size: float = 4.0,
    alpha: float = 0.5,
) -> Axes:
    if ax is None:
        _, ax = plt.subplots()
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if regimes is None:
        ax.scatter(x, y, s=point_size, color=_DEFAULT_COLOR, alpha=alpha)
    else:
        regimes = np.asarray(regimes)
        palette = regime_palette or {}
        for r in np.unique(regimes):
            mask = regimes == r
            color = palette.get(int(r), _DEFAULT_COLOR)
            ax.scatter(
                x[mask], y[mask], s=point_size, color=color, alpha=alpha,
                label=f"regime {int(r)}",
            )
    ax.axhline(0.0, color="gray", linewidth=0.5, alpha=0.4)
    ax.axvline(0.0, color="gray", linewidth=0.5, alpha=0.4)
    return ax
