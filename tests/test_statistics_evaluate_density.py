from collections.abc import Iterator
from dataclasses import dataclass

import pandas as pd

from eos.analytics.copulas.gaussian import GaussianCopula
from eos.analytics.density.pairwise import BivariateDensityForecast
from eos.analytics.evaluation.density_harness import (
    evaluate_density_path_rolling,
)
from eos.analytics.evaluation.density_likelihood import joint_log_likelihood
from eos.analytics.evaluation.diagnostics_density import lower_tail_dep
from eos.analytics.evaluation.harness import ForecastScore


@dataclass(frozen=True)
class _Fit:
    symbol_a: str = "A"
    symbol_b: str = "B"
    n_obs: int = 100


class _Forecaster:
    def forecast_path(
        self, fit, observations: pd.DataFrame,
    ) -> Iterator[tuple[pd.Timestamp, BivariateDensityForecast]]:
        for ts in observations.index:
            yield ts, BivariateDensityForecast(
                symbol_a=fit.symbol_a, symbol_b=fit.symbol_b,
                mu_a=0.0, mu_b=0.0, sigma_a=0.02, sigma_b=0.03,
                copula=GaussianCopula(rho=0.3),
            )


def test_yields_forecast_score_per_metric_per_timestamp() -> None:
    obs = pd.DataFrame(
        {"A": [0.01, 0.02, -0.01], "B": [0.005, -0.01, 0.02]},
        index=pd.to_datetime(["2024-01-01", "2024-01-02", "2024-01-03"]),
    )
    scores = list(evaluate_density_path_rolling(
        obs,
        forecaster=_Forecaster(),
        fit=_Fit(),
        density_scorers={"joint_loglik": joint_log_likelihood},
        diagnostic_scorers={"lambda_l": lower_tail_dep},
    ))
    assert len(scores) == 6   # 3 timestamps * 2 metrics
    assert all(isinstance(s, ForecastScore) for s in scores)
    metrics = {s.metric for s in scores}
    assert metrics == {"joint_loglik", "lambda_l"}


def test_empty_scorers_yields_nothing() -> None:
    obs = pd.DataFrame(
        {"A": [0.01], "B": [0.02]},
        index=pd.to_datetime(["2024-01-01"]),
    )
    scores = list(evaluate_density_path_rolling(
        obs, forecaster=_Forecaster(), fit=_Fit(),
        density_scorers={}, diagnostic_scorers={},
    ))
    assert scores == []


def test_rejects_returns_with_wrong_column_count() -> None:
    bad = pd.DataFrame(
        {"A": [0.01], "B": [0.02], "C": [0.03]},
        index=pd.to_datetime(["2024-01-01"]),
    )
    import pytest
    with pytest.raises(ValueError, match="exactly 2"):
        list(evaluate_density_path_rolling(
            bad, forecaster=_Forecaster(), fit=_Fit(),
            density_scorers={"joint_loglik": joint_log_likelihood},
        ))
