import numpy as np
import pandas as pd
import pytest

from eos.analytics.copulas.gaussian import GaussianCopula
from eos.analytics.copulas.nmvm import MVMixingDistribution, NMVMCopula
from eos.analytics.copulas.student_t import StudentTCopula
from eos.analytics.density.pairwise import BivariateDensityForecast
from eos.analytics.forecasters.pair_copula_heavy import (
    PairCopulaHEAVYForecaster,
    _FittedPairCopulaHEAVY,
)


def _simulate(seed: int, n: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    rho = 0.5
    cov = np.array([[1.0, rho], [rho, 1.0]])
    out = np.zeros((n, 2))
    rc = np.zeros((n, 2))
    h_bar = np.array([0.04, 0.04])
    h = h_bar.copy()
    alpha, beta = 0.3, 0.6
    for t in range(n):
        z = rng.multivariate_normal(mean=[0, 0], cov=cov)
        out[t] = z * np.sqrt(h)
        rc[t] = h * rng.chisquare(20, size=2) / 20
        h = (1 - alpha - beta) * h_bar + alpha * rc[t] + beta * h
    idx = pd.date_range("2024-01-01", periods=n, freq="D")
    return (
        pd.DataFrame(out, index=idx, columns=["A", "B"]),
        pd.DataFrame(rc, index=idx, columns=["A", "B"]),
    )


def test_fit_returns_fitted_pair_copula_heavy() -> None:
    ret, rc = _simulate(seed=0, n=1500)
    fit = PairCopulaHEAVYForecaster(copula_kind="gaussian").fit(ret, rc)
    assert isinstance(fit, _FittedPairCopulaHEAVY)
    assert fit.symbol_a == "A"
    assert fit.symbol_b == "B"
    assert fit.n_obs == len(ret)


def test_fit_rejects_misaligned_returns_and_rc() -> None:
    ret, rc = _simulate(seed=0, n=100)
    rc_short = rc.iloc[:50]
    with pytest.raises(ValueError, match=r"length|index"):
        PairCopulaHEAVYForecaster(copula_kind="gaussian").fit(ret, rc_short)


def test_forecast_path_yields_density_objects() -> None:
    ret, rc = _simulate(seed=0, n=1200)
    train_ret, test_ret = ret.iloc[:1000], ret.iloc[1000:]
    train_rc, test_rc = rc.iloc[:1000], rc.iloc[1000:]
    forecaster = PairCopulaHEAVYForecaster(copula_kind="gaussian")
    fit = forecaster.fit(train_ret, train_rc)
    pairs = list(forecaster.forecast_path(fit, test_ret, test_rc))
    assert len(pairs) == len(test_ret)
    for _ts, density in pairs:
        assert isinstance(density, BivariateDensityForecast)
        assert isinstance(density.copula, GaussianCopula)


def test_forecast_path_supports_student_t_copula() -> None:
    ret, rc = _simulate(seed=1, n=1200)
    train_ret, test_ret = ret.iloc[:1000], ret.iloc[1000:]
    train_rc, test_rc = rc.iloc[:1000], rc.iloc[1000:]
    forecaster = PairCopulaHEAVYForecaster(copula_kind="student_t")
    fit = forecaster.fit(train_ret, train_rc)
    pairs = list(forecaster.forecast_path(fit, test_ret, test_rc))
    assert all(isinstance(d.copula, StudentTCopula) for _, d in pairs)


def test_forecast_path_rejects_misaligned_inputs() -> None:
    ret, rc = _simulate(seed=2, n=1200)
    forecaster = PairCopulaHEAVYForecaster(copula_kind="gaussian")
    fit = forecaster.fit(ret.iloc[:1000], rc.iloc[:1000])
    bad_rc = rc.iloc[1000:].iloc[:-1]
    with pytest.raises(ValueError, match="index"):
        list(forecaster.forecast_path(fit, ret.iloc[1000:], bad_rc))


@pytest.mark.parametrize("kind", [
    "gaussian", "student_t", "clayton", "clayton_180", "skew_t",
])
def test_heavy_forecast_path_for_each_kind_yields_finite_logpdf(kind: str) -> None:
    # Use n=350 / train=300 to keep skew-t fit time manageable (~3-4 min).
    ret, rc = _simulate(seed=42, n=350)
    train_ret, test_ret = ret.iloc[:300], ret.iloc[300:]
    train_rc, test_rc = rc.iloc[:300], rc.iloc[300:]
    forecaster = PairCopulaHEAVYForecaster(copula_kind=kind)
    fit = forecaster.fit(train_ret, train_rc)
    count = 0
    for ts, forecast in forecaster.forecast_path(fit, test_ret, test_rc):
        assert isinstance(forecast, BivariateDensityForecast)
        val = forecast.logpdf(0.0, 0.0)
        assert np.isfinite(val), f"logpdf is non-finite for kind={kind} at {ts}"
        count += 1
    assert count == len(test_ret)


def _mixing() -> MVMixingDistribution:
    return MVMixingDistribution(
        w_values=np.array([0.3, 1.0, 3.0]),
        pi_values=np.array([0.2, 0.7, 0.1]),
    )


def _synth_data(n: int = 300, seed: int = 0):
    rng = np.random.default_rng(seed)
    z = rng.multivariate_normal([0, 0], [[1.0, 0.4], [0.4, 1.0]], size=n)
    idx = pd.date_range("2025-01-01", periods=n, freq="D")
    returns = pd.DataFrame(0.01 * z, columns=["A", "B"], index=idx)
    rc = pd.DataFrame(
        {"A": (0.01 * z[:, 0]) ** 2 + 1e-6, "B": (0.01 * z[:, 1]) ** 2 + 1e-6},
        index=idx,
    )
    return returns, rc


class TestPairCopulaHeavyNmvm:
    def test_init_nmvm_requires_mixing(self) -> None:
        with pytest.raises(ValueError, match="mixing"):
            PairCopulaHEAVYForecaster(copula_kind="nmvm")

    def test_init_mixing_only_valid_for_nmvm(self) -> None:
        with pytest.raises(ValueError, match="mixing"):
            PairCopulaHEAVYForecaster(
                copula_kind="gaussian", mixing=_mixing(),
            )

    def test_fit_and_forecast_path_static_copula(self) -> None:
        returns, rc = _synth_data(n=300)
        train_returns = returns.iloc[:200]
        train_rc = rc.iloc[:200]
        test_returns = returns.iloc[200:]
        test_rc = rc.iloc[200:]
        f = PairCopulaHEAVYForecaster(copula_kind="nmvm", mixing=_mixing())
        fit = f.fit(train_returns, train_rc)
        assert fit.copula_kind == "nmvm"
        forecasts = list(f.forecast_path(fit, test_returns, test_rc))
        assert len(forecasts) == len(test_returns)
        copulas = [fc[1].copula for fc in forecasts]
        assert all(isinstance(c, NMVMCopula) for c in copulas)
        for c in copulas[1:]:
            np.testing.assert_array_equal(c.gamma, copulas[0].gamma)
            np.testing.assert_array_equal(c.correlation, copulas[0].correlation)
