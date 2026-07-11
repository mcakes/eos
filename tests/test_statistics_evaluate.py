from collections.abc import Iterator

import numpy as np
import pandas as pd

from eos.analytics.estimators.sample import SampleCovariance
from eos.analytics.evaluation.diagnostics import largest_eigenvalue
from eos.analytics.evaluation.distance import frobenius_distance
from eos.analytics.evaluation.harness import ForecastScore, evaluate_rolling
from eos.analytics.evaluation.likelihood import gaussian_log_likelihood
from eos.analytics.forecasters.static import StaticForecaster


def _rets(n: int = 100) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    idx = pd.date_range("2024-01-01", periods=n, freq="1min", tz="UTC")
    return pd.DataFrame(
        rng.standard_normal((n, 2)), columns=["A", "B"], index=idx,
    )


def test_yields_one_score_per_timestamp_per_metric() -> None:
    rets = _rets(50)
    fit = SampleCovariance().fit(rets.iloc[:30])
    scores = list(evaluate_rolling(
        rets.iloc[30:], forecaster=StaticForecaster(), fit=fit, realized_window=10,
        matrix_scorers={"frob": frobenius_distance},
        vector_scorers={"loglik": gaussian_log_likelihood},
        diagnostic_scorers={"lambda_max": largest_eigenvalue},
    ))
    assert all(isinstance(s, ForecastScore) for s in scores)
    metrics = {s.metric for s in scores}
    assert metrics == {"frob", "loglik", "lambda_max"}


def test_returns_iterator() -> None:
    rets = _rets(50)
    fit = SampleCovariance().fit(rets.iloc[:30])
    out = evaluate_rolling(
        rets.iloc[30:], forecaster=StaticForecaster(), fit=fit, realized_window=10,
        matrix_scorers={"frob": frobenius_distance},
        vector_scorers={},
    )
    assert isinstance(out, Iterator)
    first = next(out)
    assert isinstance(first, ForecastScore)


def test_no_scorers_yields_nothing() -> None:
    rets = _rets(50)
    fit = SampleCovariance().fit(rets.iloc[:30])
    out = list(evaluate_rolling(
        rets.iloc[30:], forecaster=StaticForecaster(), fit=fit, realized_window=10,
        matrix_scorers={}, vector_scorers={},
    ))
    assert out == []


def test_diagnostic_scorers_only_use_predicted_cov() -> None:
    rets = _rets(50)
    fit = SampleCovariance().fit(rets.iloc[:30])
    scores = list(evaluate_rolling(
        rets.iloc[30:], forecaster=StaticForecaster(), fit=fit, realized_window=10,
        matrix_scorers={}, vector_scorers={},
        diagnostic_scorers={"lambda_max": largest_eigenvalue},
    ))
    values = {s.value for s in scores}
    assert len(values) == 1  # constant predicted cov ⇒ constant lambda_max
