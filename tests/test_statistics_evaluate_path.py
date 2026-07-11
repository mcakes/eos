from collections.abc import Iterator

import numpy as np
import pandas as pd

from eos.analytics.estimators._cdcc_recursion import cdcc_step, correlation_from_q
from eos.analytics.estimators.dcc import DCCGARCH
from eos.analytics.evaluation.diagnostics import largest_eigenvalue
from eos.analytics.evaluation.distance import frobenius_distance
from eos.analytics.evaluation.harness import ForecastScore, evaluate_path_rolling
from eos.analytics.evaluation.likelihood import gaussian_log_likelihood
from eos.analytics.forecasters.dcc_filter import DCCFilterForecaster


def _simulate_dcc(
    *, n: int, alpha: float, beta: float, q_bar: np.ndarray, seed: int,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n_assets = q_bar.shape[0]
    q = q_bar.copy()
    rets = np.zeros((n, n_assets))
    for t in range(n):
        r = correlation_from_q(q)
        rets[t] = rng.multivariate_normal(np.zeros(n_assets), r) * 0.01
        z_t = rets[t] / 0.01
        q = cdcc_step(q, z_t, q_bar=q_bar, alpha=alpha, beta=beta)
    idx = pd.date_range("2024-01-01", periods=n, freq="1min", tz="UTC")
    cols = [f"S{i}" for i in range(n_assets)]
    return pd.DataFrame(rets, index=idx, columns=cols)


def test_path_harness_yields_one_score_per_metric_per_timestamp() -> None:
    q_bar = np.array([[1.0, 0.3], [0.3, 1.0]])
    rets = _simulate_dcc(n=2000, alpha=0.04, beta=0.92, q_bar=q_bar, seed=0)
    train, test = rets.iloc[:1500], rets.iloc[1500:]
    fit = DCCGARCH().fit(train)
    scores = list(evaluate_path_rolling(
        test, forecaster=DCCFilterForecaster(), fit=fit, realized_window=20,
        matrix_scorers={"frob": frobenius_distance},
        vector_scorers={"loglik": gaussian_log_likelihood},
        diagnostic_scorers={"lambda_max": largest_eigenvalue},
    ))
    assert all(isinstance(s, ForecastScore) for s in scores)
    metrics = {s.metric for s in scores}
    assert metrics == {"frob", "loglik", "lambda_max"}


def test_path_harness_returns_iterator() -> None:
    q_bar = np.array([[1.0, 0.3], [0.3, 1.0]])
    rets = _simulate_dcc(n=1500, alpha=0.04, beta=0.92, q_bar=q_bar, seed=1)
    train, test = rets.iloc[:1000], rets.iloc[1000:]
    fit = DCCGARCH().fit(train)
    out = evaluate_path_rolling(
        test, forecaster=DCCFilterForecaster(), fit=fit, realized_window=20,
        matrix_scorers={"frob": frobenius_distance},
        vector_scorers={},
    )
    assert isinstance(out, Iterator)
    first = next(out)
    assert isinstance(first, ForecastScore)


def test_path_harness_no_scorers_yields_nothing() -> None:
    q_bar = np.array([[1.0, 0.3], [0.3, 1.0]])
    rets = _simulate_dcc(n=1500, alpha=0.04, beta=0.92, q_bar=q_bar, seed=2)
    train, test = rets.iloc[:1000], rets.iloc[1000:]
    fit = DCCGARCH().fit(train)
    out = list(evaluate_path_rolling(
        test, forecaster=DCCFilterForecaster(), fit=fit, realized_window=20,
        matrix_scorers={}, vector_scorers={},
    ))
    assert out == []


def test_path_harness_diagnostic_scorers_only() -> None:
    q_bar = np.array([[1.0, 0.3], [0.3, 1.0]])
    rets = _simulate_dcc(n=1500, alpha=0.04, beta=0.92, q_bar=q_bar, seed=3)
    train, test = rets.iloc[:1000], rets.iloc[1000:]
    fit = DCCGARCH().fit(train)
    scores = list(evaluate_path_rolling(
        test, forecaster=DCCFilterForecaster(), fit=fit, realized_window=20,
        matrix_scorers={}, vector_scorers={},
        diagnostic_scorers={"lambda_max": largest_eigenvalue},
    ))
    # DCC predictions vary across t, so lambda_max should also vary
    values = {s.value for s in scores}
    assert len(values) > 1
