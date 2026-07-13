"""The boundary guarantee: symbol identity survives through the forecaster/density
families and re-enters the domain as validated matrices.

The regression this guards against: the pair-copula fit used to stringify its
columns (``str(c)``), so the filter-time guard rejected the very frame it was fit
on. It now preserves the column labels, so identity round-trips. `covariance_
forecast_of` is the return path — bare forecast frames promoted back to labelled
`CovarianceMatrix` objects, with the domain refusing positional (non-`str`) labels.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from eos.analytics.density.pairwise import BivariateDensityForecast
from eos.analytics.forecasters.base import covariance_forecast_of
from eos.analytics.forecasters.pair_copula_garch import PairCopulaGARCHForecaster
from eos.domain.matrices import CovarianceMatrix

A = "AAA"
B = "BBB"


def _simulate_pair(*, rho: float = 0.4, n: int = 1500, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    cov = np.array([[1.0, rho], [rho, 1.0]])
    z = rng.multivariate_normal(mean=[0.0, 0.0], cov=cov, size=n)
    omega, a, b = 0.02, 0.05, 0.9
    out = np.zeros((n, 2))
    h = np.array([omega / (1 - a - b), omega / (1 - a - b)])
    for t in range(n):
        out[t] = z[t] * np.sqrt(h)
        h = omega + a * out[t] ** 2 + b * h
    idx = pd.date_range("2024-01-01", periods=n, freq="D")
    return pd.DataFrame(out, index=idx, columns=[A, B])


def test_pair_copula_garch_fit_preserves_symbol_identity() -> None:
    fit = PairCopulaGARCHForecaster(copula_kind="gaussian").fit(_simulate_pair())
    assert fit.symbol_a == A
    assert fit.symbol_b == B


def test_pair_copula_garch_forecast_path_round_trips_its_fit_columns() -> None:
    """Before the label-preservation fix this raised: the fit stringified the
    columns, so the filter-time guard rejected the same frame it was fit on."""
    returns = _simulate_pair()
    train, test = returns.iloc[:1200], returns.iloc[1200:]
    forecaster = PairCopulaGARCHForecaster(copula_kind="gaussian")
    fit = forecaster.fit(train)

    pairs = list(forecaster.forecast_path(fit, test))

    assert len(pairs) == len(test)
    for _ts, density in pairs:
        assert isinstance(density, BivariateDensityForecast)
        assert density.symbol_a == A
        assert density.symbol_b == B


def test_covariance_forecast_of_promotes_labelled_frames() -> None:
    frame = pd.DataFrame([[4.0, 1.0], [1.0, 9.0]], index=[A, B], columns=[A, B])
    promoted = covariance_forecast_of([frame, frame], n_obs=250)
    assert len(promoted) == 2
    assert all(isinstance(m, CovarianceMatrix) for m in promoted)
    assert promoted[0].frame.columns.tolist() == [A, B]
    assert promoted[0].n_obs == 250


def test_covariance_forecast_of_refuses_positional_labels() -> None:
    """Promotion is the boundary where the domain reasserts a labelled matrix:
    a forecast frame with positional (non-`str`) columns cannot be promoted."""
    frame = pd.DataFrame([[4.0, 1.0], [1.0, 9.0]], index=[0, 1], columns=[0, 1])
    with pytest.raises(TypeError, match="str symbols"):
        covariance_forecast_of([frame], n_obs=250)
