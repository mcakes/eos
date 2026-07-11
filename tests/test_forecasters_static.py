import numpy as np
import pandas as pd

from eos.analytics.estimators.sample import SampleCovariance
from eos.analytics.forecasters.base import CovarianceForecaster
from eos.analytics.forecasters.static import StaticForecaster


def _rets() -> pd.DataFrame:
    idx = pd.date_range("2024-01-01", periods=100, freq="1min", tz="UTC")
    rng = np.random.default_rng(0)
    return pd.DataFrame(
        rng.standard_normal((100, 2)), columns=["A", "B"], index=idx,
    )


def test_static_forecaster_satisfies_protocol() -> None:
    forecaster: CovarianceForecaster = StaticForecaster()
    assert isinstance(forecaster, CovarianceForecaster)


def test_static_forecast_returns_h_copies_of_fit_cov() -> None:
    fit = SampleCovariance().fit(_rets())
    forecaster = StaticForecaster()
    forecasts = forecaster.forecast(fit, h=3)
    assert len(forecasts) == 3
    pd.testing.assert_frame_equal(forecasts[0], fit.covariance)
    pd.testing.assert_frame_equal(forecasts[1], fit.covariance)
    pd.testing.assert_frame_equal(forecasts[2], fit.covariance)


def test_static_forecast_default_h_is_one() -> None:
    fit = SampleCovariance().fit(_rets())
    forecasts = StaticForecaster().forecast(fit)
    assert len(forecasts) == 1
