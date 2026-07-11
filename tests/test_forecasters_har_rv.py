import numpy as np
import pandas as pd
import pytest

from eos.analytics.forecasters.har_rv import HARRVForecaster, _FittedHARRV


def _cov_series(
    *, n: int, p: int = 2, seed: int = 0,
) -> list[tuple[pd.Timestamp, pd.DataFrame]]:
    """Synthetic cov-matrix series: each entry is identity scaled by a value
    drifting through random walk. Realistic shape; not necessarily PD-stable
    after HAR forecast (PD-floor handles that)."""
    rng = np.random.default_rng(seed)
    cols = [f"S{i}" for i in range(p)]
    out: list[tuple[pd.Timestamp, pd.DataFrame]] = []
    base = np.eye(p) * 1e-4
    for i in range(n):
        noise = rng.normal(0, 1e-5, size=(p, p))
        sym = (noise + noise.T) / 2
        cov = base + sym + np.eye(p) * 1e-5
        out.append(
            (pd.Timestamp("2024-01-02", tz="UTC") + pd.Timedelta(days=i),
             pd.DataFrame(cov, index=cols, columns=cols)),
        )
    return out


def test_fit_returns_fitted_har_rv() -> None:
    series = _cov_series(n=20, p=2)
    fit = HARRVForecaster(window_d=1, window_w=2, window_m=3).fit(series)
    assert isinstance(fit, _FittedHARRV)
    assert fit.coefficients.shape == (2, 2, 4)
    assert fit.cov_history.shape == (20, 2, 2)
    assert fit.symbols == ("S0", "S1")
    assert fit.window_m == 3


def test_fit_recovers_synthetic_per_cell_har() -> None:
    """Build a cov-matrix series where each cell follows a known HAR DGP;
    check the recovered coefficients are close to true values."""
    rng = np.random.default_rng(0)
    n = 600
    p = 2
    window_d, window_w, window_m = 1, 5, 22
    beta_true = np.array([1e-6, 0.4, 0.3, 0.2])
    cells = np.full((p, p, n), beta_true[0] / max(1 - beta_true[1:].sum(), 1e-3))
    for t in range(window_m, n - 1):
        for i in range(p):
            for j in range(p):
                feat_d = cells[i, j, t]
                feat_w = cells[i, j, t - window_w + 1 : t + 1].mean()
                feat_m = cells[i, j, t - window_m + 1 : t + 1].mean()
                eps = rng.normal(0, 1e-7)
                cells[i, j, t + 1] = (
                    beta_true[0]
                    + beta_true[1] * feat_d
                    + beta_true[2] * feat_w
                    + beta_true[3] * feat_m
                    + eps
                )
    cols = [f"S{i}" for i in range(p)]
    series = [
        (pd.Timestamp("2024-01-02", tz="UTC") + pd.Timedelta(days=k),
         pd.DataFrame(cells[:, :, k], index=cols, columns=cols))
        for k in range(n)
    ]
    fit = HARRVForecaster(
        window_d=window_d, window_w=window_w, window_m=window_m,
    ).fit(series)
    np.testing.assert_allclose(fit.coefficients[0, 0], beta_true, atol=0.1)
    np.testing.assert_allclose(fit.coefficients[0, 1], beta_true, atol=0.1)


def test_forecast_returns_pd_dataframe() -> None:
    series = _cov_series(n=20, p=3)
    fit = HARRVForecaster(window_d=1, window_w=2, window_m=3).fit(series)
    forecast = HARRVForecaster(window_d=1, window_w=2, window_m=3).forecast(fit)
    assert isinstance(forecast, pd.DataFrame)
    assert forecast.shape == (3, 3)
    assert list(forecast.columns) == ["S0", "S1", "S2"]
    eigs = np.linalg.eigvalsh(forecast.to_numpy())
    assert (eigs > -1e-10).all()


def test_forecast_is_symmetric() -> None:
    series = _cov_series(n=20, p=2)
    fit = HARRVForecaster(window_d=1, window_w=2, window_m=3).fit(series)
    forecast = HARRVForecaster(window_d=1, window_w=2, window_m=3).forecast(fit)
    np.testing.assert_allclose(forecast.to_numpy(), forecast.to_numpy().T, rtol=1e-12)


def test_update_extends_history_by_one() -> None:
    series = _cov_series(n=20, p=2)
    fit = HARRVForecaster(window_d=1, window_w=2, window_m=3).fit(series)
    cols = list(fit.symbols)
    new_cov = pd.DataFrame(
        np.eye(2) * 2e-4, index=cols, columns=cols,
    )
    new_fit = HARRVForecaster(
        window_d=1, window_w=2, window_m=3,
    ).update(fit, new_cov)
    assert new_fit.cov_history.shape == (21, 2, 2)
    np.testing.assert_allclose(new_fit.cov_history[-1], new_cov.to_numpy())
    np.testing.assert_allclose(new_fit.coefficients, fit.coefficients)


def test_fit_rejects_too_short_series() -> None:
    series = _cov_series(n=4, p=2)  # window_m=3 needs at least 5
    with pytest.raises(ValueError, match="too short"):
        HARRVForecaster(window_d=1, window_w=2, window_m=3).fit(series)


def test_fit_rejects_inconsistent_shapes() -> None:
    cols2 = ["A", "B"]
    cols3 = ["A", "B", "C"]
    series = [
        (pd.Timestamp("2024-01-02", tz="UTC"),
         pd.DataFrame(np.eye(2), index=cols2, columns=cols2)),
        (pd.Timestamp("2024-01-03", tz="UTC"),
         pd.DataFrame(np.eye(3), index=cols3, columns=cols3)),
    ]
    with pytest.raises(ValueError, match=r"shape|columns"):
        HARRVForecaster(window_d=1, window_w=2, window_m=3).fit(series)


def test_fit_rejects_non_finite_values() -> None:
    series = _cov_series(n=10, p=2)
    series[3][1].iloc[0, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        HARRVForecaster(window_d=1, window_w=2, window_m=3).fit(series)


def test_update_rejects_shape_mismatch() -> None:
    series = _cov_series(n=20, p=2)
    fit = HARRVForecaster(window_d=1, window_w=2, window_m=3).fit(series)
    bad = pd.DataFrame(np.eye(3), index=["A", "B", "C"], columns=["A", "B", "C"])
    with pytest.raises(ValueError, match=r"shape|columns"):
        HARRVForecaster(window_d=1, window_w=2, window_m=3).update(fit, bad)
