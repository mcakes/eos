"""Signed residual grids: empirical log-density minus model log-density."""
from __future__ import annotations

import numpy as np

from eos.analytics.copulas.base import BivariateCopula
from eos.analytics.density.empirical.copula import empirical_copula
from eos.analytics.density.empirical.kde2d import KDE2DResult, kde2d
from eos.analytics.density.pairwise import BivariateDensityForecast

_LOG_DENSITY_FLOOR = -50.0  # floor for log(empirical_kde) when kde ~ 0


def copula_residual_grid(
    x: np.ndarray, y: np.ndarray, copula: BivariateCopula, *,
    gridsize: int = 48,
    bw_scale: float = 1.2,
) -> KDE2DResult:
    """Log-density residual: log(empirical copula density) - log(model copula density).

    Positive values indicate more empirical mass than the model predicts;
    negative values indicate less. The result spans [0,1]^2.
    """
    empirical = empirical_copula(x, y, gridsize=gridsize, bw_scale=bw_scale)
    n = empirical.grid.shape[0]
    log_residual = np.zeros_like(empirical.grid)
    eps = 1e-6
    for i in range(n):
        ui = float(min(max(empirical.x_edges[i], eps), 1.0 - eps))
        for j in range(n):
            vj = float(min(max(empirical.y_edges[j], eps), 1.0 - eps))
            log_model = float(copula.logpdf_uv(ui, vj))
            log_emp = float(np.log(max(empirical.grid[i, j], 1e-300)))
            log_residual[i, j] = max(log_emp, _LOG_DENSITY_FLOOR) - log_model
    return KDE2DResult(
        grid=log_residual,
        x_edges=empirical.x_edges,
        y_edges=empirical.y_edges,
        bandwidth=empirical.bandwidth,
        n_obs=empirical.n_obs,
    )


def density_residual_grid(
    x: np.ndarray, y: np.ndarray, forecast: BivariateDensityForecast, *,
    gridsize: int = 64,
    bw_scale: float = 1.0,
    pad_sigmas: float = 3.5,
) -> KDE2DResult:
    """Log-density residual: log(empirical KDE) - log(model joint density).

    Positive values indicate more empirical mass than the model predicts.
    """
    empirical = kde2d(
        x, y, gridsize=gridsize, bw_scale=bw_scale, pad_sigmas=pad_sigmas,
    )
    n = empirical.grid.shape[0]
    log_residual = np.zeros_like(empirical.grid)
    for i in range(n):
        xi = float(empirical.x_edges[i])
        for j in range(n):
            yj = float(empirical.y_edges[j])
            log_model = float(forecast.logpdf(xi, yj))
            log_emp = float(np.log(max(empirical.grid[i, j], 1e-300)))
            log_residual[i, j] = max(log_emp, _LOG_DENSITY_FLOOR) - log_model
    return KDE2DResult(
        grid=log_residual,
        x_edges=empirical.x_edges,
        y_edges=empirical.y_edges,
        bandwidth=empirical.bandwidth,
        n_obs=empirical.n_obs,
    )
