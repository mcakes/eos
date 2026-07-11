"""Nonparametric density estimation: 2-D KDE, empirical copula, residual grids."""
from eos.analytics.density.empirical.copula import empirical_copula
from eos.analytics.density.empirical.kde2d import KDE2DResult, kde2d
from eos.analytics.density.empirical.residual import (
    copula_residual_grid,
    density_residual_grid,
)

__all__ = [
    "KDE2DResult",
    "copula_residual_grid",
    "density_residual_grid",
    "empirical_copula",
    "kde2d",
]
