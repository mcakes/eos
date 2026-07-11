"""Colormaps used by viz plotters: thermal, ocean, diverge."""
from __future__ import annotations

from matplotlib.colors import LinearSegmentedColormap

THERMAL = LinearSegmentedColormap.from_list(
    "eos_thermal",
    [
        (0.00, "#000000"),
        (0.15, "#000050"),
        (0.35, "#3c00a0"),
        (0.55, "#c80064"),
        (0.75, "#f08000"),
        (1.00, "#ffffff"),
    ],
)

OCEAN = LinearSegmentedColormap.from_list(
    "eos_ocean",
    [
        (0.00, "#001e2e"),
        (0.20, "#003c5e"),
        (0.50, "#288caa"),
        (0.80, "#a0d0d2"),
        (1.00, "#ffffff"),
    ],
)

DIVERGE = LinearSegmentedColormap.from_list(
    "eos_diverge",
    [(0.0, "#1e3c8c"), (0.5, "#ffffff"), (1.0, "#c81e1e")],
)


def colormap_for(scheme: str) -> LinearSegmentedColormap:
    if scheme == "thermal":
        return THERMAL
    if scheme == "ocean":
        return OCEAN
    if scheme == "diverge":
        return DIVERGE
    raise ValueError(
        f"unknown colorscheme {scheme!r}; expected 'thermal', 'ocean', or 'diverge'"
    )
