from collections.abc import Iterator
from dataclasses import dataclass

import pandas as pd

from eos.analytics.copulas.gaussian import GaussianCopula
from eos.analytics.density.pairwise import BivariateDensityForecast
from eos.analytics.forecasters.base import (
    DensityPathForecaster,
    FittedPairwiseDensity,
)


@dataclass(frozen=True)
class _FakeFit:
    symbol_a: str = "A"
    symbol_b: str = "B"
    n_obs: int = 100


class _FakeForecaster:
    def forecast_path(
        self, fit: FittedPairwiseDensity, observations: pd.DataFrame,
    ) -> Iterator[tuple[pd.Timestamp, BivariateDensityForecast]]:
        for ts in observations.index:
            yield ts, BivariateDensityForecast(
                symbol_a=fit.symbol_a, symbol_b=fit.symbol_b,
                mu_a=0.0, mu_b=0.0, sigma_a=0.02, sigma_b=0.03,
                copula=GaussianCopula(rho=0.3),
            )


def test_fitted_pairwise_density_protocol_runtime_check() -> None:
    assert isinstance(_FakeFit(), FittedPairwiseDensity)


def test_density_path_forecaster_protocol_runtime_check() -> None:
    assert isinstance(_FakeForecaster(), DensityPathForecaster)


def test_density_path_forecaster_yields_density_objects() -> None:
    fit = _FakeFit()
    obs = pd.DataFrame(
        {"A": [0.01], "B": [0.02]},
        index=pd.to_datetime(["2024-01-01"]),
    )
    pairs = list(_FakeForecaster().forecast_path(fit, obs))
    assert len(pairs) == 1
    _ts, density = pairs[0]
    assert isinstance(density, BivariateDensityForecast)
