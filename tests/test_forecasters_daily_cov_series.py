import numpy as np
import pandas as pd
import pytest

from eos.analytics.estimators.sample import SampleCovariance
from eos.analytics.forecasters._daily_cov_series import daily_realized_cov_series


def _intraday(n_per_day: int = 60, n_days: int = 3, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = n_per_day * n_days
    # Create freq such that n_per_day observations fit within one calendar day
    # 24 hours = 1440 minutes, so freq = 1440 / n_per_day minutes
    freq_min = 1440 / n_per_day
    idx = pd.date_range("2024-01-02", periods=rows, freq=f"{freq_min}min", tz="UTC")
    return pd.DataFrame(
        rng.normal(0, 0.001, size=(rows, 2)),
        index=idx,
        columns=["A", "B"],
    )


def test_yields_one_pair_per_day() -> None:
    rets = _intraday(n_per_day=60, n_days=3)
    pairs = list(daily_realized_cov_series(
        rets, estimator=SampleCovariance(), period="1D",
    ))
    assert len(pairs) == 3


def test_each_yielded_cov_matches_estimator_on_group() -> None:
    rets = _intraday(n_per_day=60, n_days=2)
    pairs = list(daily_realized_cov_series(
        rets, estimator=SampleCovariance(), period="1D",
    ))
    first_day_returns = rets[rets.index < pd.Timestamp("2024-01-03", tz="UTC")]
    expected = SampleCovariance().fit(first_day_returns).covariance
    np.testing.assert_allclose(
        pairs[0][1].to_numpy(), expected.to_numpy(),
    )


def test_yielded_pair_index_is_period_end() -> None:
    rets = _intraday(n_per_day=60, n_days=2)
    pairs = list(daily_realized_cov_series(
        rets, estimator=SampleCovariance(), period="1D",
    ))
    # Period "1D" starting 2024-01-02 14:30 UTC → first group's floor key is 2024-01-02
    assert pairs[0][0] == pd.Timestamp("2024-01-02", tz="UTC")
    assert pairs[1][0] == pd.Timestamp("2024-01-03", tz="UTC")


def test_empty_input_returns_empty() -> None:
    empty = pd.DataFrame(
        columns=["A", "B"],
        index=pd.DatetimeIndex([], tz="UTC"),
    )
    pairs = list(daily_realized_cov_series(
        empty, estimator=SampleCovariance(), period="1D",
    ))
    assert pairs == []


def test_rejects_naive_index() -> None:
    rets = _intraday(n_per_day=10, n_days=2).tz_localize(None)
    with pytest.raises(ValueError, match="tz-aware"):
        list(daily_realized_cov_series(
            rets, estimator=SampleCovariance(), period="1D",
        ))


def test_skips_groups_too_small_for_estimator() -> None:
    """SampleCovariance needs at least 2 obs; if a period has only 1 obs,
    we skip that period silently rather than raising."""
    idx = pd.DatetimeIndex(
        [
            "2024-01-02 23:59",
            "2024-01-03 00:00",
            "2024-01-03 00:01",
            "2024-01-03 00:02",
        ],
        tz="UTC",
    )
    rets = pd.DataFrame(
        np.array([[0.01, 0.02], [0.01, 0.02], [0.01, 0.02], [0.01, 0.02]]),
        index=idx,
        columns=["A", "B"],
    )
    pairs = list(daily_realized_cov_series(
        rets, estimator=SampleCovariance(), period="1D",
    ))
    assert len(pairs) == 1
    assert pairs[0][0] == pd.Timestamp("2024-01-03", tz="UTC")
