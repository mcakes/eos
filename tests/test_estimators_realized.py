import numpy as np
import pandas as pd

from eos.analytics.estimators.realized import rolling_realized_covariance


def _returns(n: int = 10) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    idx = pd.date_range("2024-01-02 09:30", periods=n, freq="1min", tz="UTC")
    return pd.DataFrame(
        rng.standard_normal((n, 2)), columns=["A", "B"], index=idx,
    )


def test_realized_yields_one_pair_per_window() -> None:
    rets = _returns(10)
    out = list(rolling_realized_covariance(rets, window=5))
    assert len(out) == 6  # indices 4..9


def test_realized_first_pair_is_cov_of_first_window() -> None:
    rets = _returns(10)
    out = list(rolling_realized_covariance(rets, window=5))
    ts, cov = out[0]
    expected_cov = pd.DataFrame(
        np.cov(rets.iloc[:5].to_numpy(), rowvar=False),
        index=["A", "B"], columns=["A", "B"],
    )
    np.testing.assert_allclose(cov.to_numpy(), expected_cov.to_numpy())
    assert ts == rets.index[4]


def test_realized_min_periods_short_window_yields_partial_pairs() -> None:
    rets = _returns(10)
    out = list(rolling_realized_covariance(rets, window=5, min_periods=3))
    assert len(out) == 8  # indices 2..9


def test_realized_iterator_is_lazy() -> None:
    rets = _returns(100)
    gen = rolling_realized_covariance(rets, window=10)
    first = next(gen)
    assert first[0] == rets.index[9]
