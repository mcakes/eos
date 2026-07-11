from __future__ import annotations

from collections.abc import Iterator

import numpy as np
import pandas as pd
import pytest

from eos.analytics.estimators.base import FittedCovariance
from eos.analytics.evaluation.harness import (
    evaluate_path_rolling,
    evaluate_path_rolling_split,
)


class _ConstantFit:
    covariance = pd.DataFrame(
        [[1.0, 0.2], [0.2, 1.0]], index=["A", "B"], columns=["A", "B"],
    )
    correlation = pd.DataFrame(
        [[1.0, 0.2], [0.2, 1.0]], index=["A", "B"], columns=["A", "B"],
    )
    n_obs = 100


class _ConstantPathForecaster:
    """Yields the same constant cov for every row regardless of observations."""

    def __init__(self, cov: pd.DataFrame) -> None:
        self._cov = cov

    def forecast_path(
        self, fit: FittedCovariance, observations: pd.DataFrame,
    ) -> Iterator[tuple[pd.Timestamp, pd.DataFrame]]:
        del fit
        for ts in observations.index:
            yield ts, self._cov


def _frob(a: pd.DataFrame, b: pd.DataFrame) -> float:
    return float(np.linalg.norm(a.to_numpy() - b.to_numpy(), ord="fro"))


def _make_returns(
    rng: np.random.Generator, t: int, cols: list[str],
) -> pd.DataFrame:
    return pd.DataFrame(
        rng.standard_normal((t, len(cols))),
        columns=cols,
        index=pd.date_range("2024-01-02", periods=t, freq="min", tz="UTC"),
    )


def test_matches_evaluate_path_rolling_when_frames_equal() -> None:
    """Sanity check: split evaluator with identical scoring/observation
    frames should produce the same scores as the original."""
    rng = np.random.default_rng(0)
    returns = _make_returns(rng, t=80, cols=["A", "B"])
    fit = _ConstantFit()
    forecaster = _ConstantPathForecaster(fit.covariance)
    a = list(evaluate_path_rolling(
        returns,
        forecaster=forecaster,
        fit=fit,
        realized_window=20,
        matrix_scorers={"frob": _frob},
        vector_scorers={},
    ))
    b = list(evaluate_path_rolling_split(
        returns_for_scoring=returns,
        observations_for_forecaster=returns,
        forecaster=forecaster,
        fit=fit,
        realized_window=20,
        matrix_scorers={"frob": _frob},
        vector_scorers={},
    ))
    assert len(a) == len(b)
    for sa, sb in zip(a, b, strict=True):
        assert sa.timestamp == sb.timestamp
        assert sa.metric == sb.metric
        assert sa.value == pytest.approx(sb.value)


def test_uses_scoring_frame_for_realized_target_and_observations_for_iteration() -> None:
    """When scoring frame is on indices (K=2) and observations is on
    constituents (N=4), the realized target is computed from indices."""
    rng = np.random.default_rng(1)
    scoring = _make_returns(rng, t=80, cols=["IDX_A", "IDX_B"])
    obs = _make_returns(rng, t=80, cols=["C1", "C2", "C3", "C4"])
    # Align indices
    obs.index = scoring.index

    fit = _ConstantFit()
    forecaster = _ConstantPathForecaster(fit.covariance)
    out = list(evaluate_path_rolling_split(
        returns_for_scoring=scoring,
        observations_for_forecaster=obs,
        forecaster=forecaster,
        fit=fit,
        realized_window=20,
        matrix_scorers={"frob": _frob},
        vector_scorers={},
    ))
    assert len(out) > 0
    # Scores reference matrix scorer on (predicted, realized_from_scoring)
    # so each score's value must be a finite float
    for s in out:
        assert np.isfinite(s.value)


def test_rejects_index_mismatch() -> None:
    rng = np.random.default_rng(2)
    scoring = _make_returns(rng, t=50, cols=["A", "B"])
    obs = _make_returns(rng, t=50, cols=["C1", "C2"])
    obs.index = pd.date_range(
        "2030-01-01", periods=50, freq="min", tz="UTC",
    )  # different
    fit = _ConstantFit()
    forecaster = _ConstantPathForecaster(fit.covariance)
    with pytest.raises(ValueError, match="index"):
        list(evaluate_path_rolling_split(
            returns_for_scoring=scoring,
            observations_for_forecaster=obs,
            forecaster=forecaster,
            fit=fit,
            realized_window=20,
            matrix_scorers={"frob": _frob},
            vector_scorers={},
        ))


def test_rejects_empty_frames() -> None:
    fit = _ConstantFit()
    forecaster = _ConstantPathForecaster(fit.covariance)
    empty = pd.DataFrame()
    with pytest.raises(ValueError, match="empty"):
        list(evaluate_path_rolling_split(
            returns_for_scoring=empty,
            observations_for_forecaster=empty,
            forecaster=forecaster,
            fit=fit,
            realized_window=20,
            matrix_scorers={"frob": _frob},
            vector_scorers={},
        ))
