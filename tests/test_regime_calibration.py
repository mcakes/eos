"""Tests for eos.analytics.regime."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from eos.analytics.regime import rogers_satchell_vol


def _ohlc_constant(n_days: int, value: float = 100.0) -> pd.DataFrame:
    """OHLC where H=L=O=C=value every day (zero RS variance)."""
    idx = pd.date_range("2020-01-01", periods=n_days, freq="D")
    return pd.DataFrame({
        "open": value, "high": value, "low": value, "close": value,
    }, index=idx)


def _ohlc_known_day(o: float, h: float, l: float, c: float) -> pd.DataFrame:
    """Single-day OHLC frame for hand-computing RS."""
    idx = pd.date_range("2020-01-01", periods=1, freq="D")
    return pd.DataFrame(
        {"open": [o], "high": [h], "low": [l], "close": [c]}, index=idx,
    )


class TestRogersSatchellVol:
    def test_zero_when_degenerate_intraday(self) -> None:
        ohlc = {"AAA": _ohlc_constant(60)}
        vol = rogers_satchell_vol(ohlc, half_life=5)
        np.testing.assert_allclose(vol["AAA"].values, 0.0, atol=1e-15)

    def test_hand_computed_single_day(self) -> None:
        # O=100, H=110, L=90, C=100 — symmetric around 100.
        # RS = log(110/100)*log(110/100) + log(90/100)*log(90/100)
        #    = (log 1.1)^2 + (log 0.9)^2
        ohlc = {"AAA": _ohlc_known_day(100.0, 110.0, 90.0, 100.0)}
        # half_life=1 with adjust=False: smoother weight on first
        # observation is 1.0 (no prior), so output equals the raw RS.
        vol = rogers_satchell_vol(ohlc, half_life=1)
        expected = math.log(1.1) ** 2 + math.log(0.9) ** 2
        assert vol["AAA"].iloc[0] == pytest.approx(expected, abs=1e-12)

    def test_matches_naive_loop(self) -> None:
        rng = np.random.default_rng(0)
        n = 50
        idx = pd.date_range("2020-01-01", periods=n, freq="D")
        c = 100.0 + rng.standard_normal(n).cumsum()
        h = c + np.abs(rng.standard_normal(n))
        l = c - np.abs(rng.standard_normal(n))
        o = c + 0.1 * rng.standard_normal(n)
        ohlc = {"AAA": pd.DataFrame(
            {"open": o, "high": h, "low": l, "close": c}, index=idx,
        )}
        half_life = 5
        vol = rogers_satchell_vol(ohlc, half_life=half_life)
        # Independent oracle: scalar loop computing raw RS per day, then
        # an EWMA with the standard pandas halflife semantics
        # (alpha = 1 - 0.5^(1/half_life), adjust=False recursion).
        raw_rs = np.array([
            math.log(h[i] / c[i]) * math.log(h[i] / o[i])
            + math.log(l[i] / c[i]) * math.log(l[i] / o[i])
            for i in range(n)
        ])
        alpha = 1.0 - 0.5 ** (1.0 / half_life)
        expected = np.empty(n)
        expected[0] = raw_rs[0]
        for i in range(1, n):
            expected[i] = alpha * raw_rs[i] + (1.0 - alpha) * expected[i - 1]
        np.testing.assert_allclose(vol["AAA"].values, expected, atol=1e-12)

    def test_n_symbols_in_n_columns_out(self) -> None:
        ohlc = {"AAA": _ohlc_constant(60), "BBB": _ohlc_constant(60)}
        vol = rogers_satchell_vol(ohlc, half_life=5)
        assert list(vol.columns) == ["AAA", "BBB"]
        assert len(vol) == 60

    def test_nan_propagates(self) -> None:
        df = _ohlc_constant(10)
        df.iloc[3, df.columns.get_loc("high")] = np.nan
        vol = rogers_satchell_vol({"AAA": df}, half_life=5)
        # NaN on day 3 contaminates the EWMA from day 3 onward.
        assert np.isnan(vol["AAA"].iloc[3])

    def test_rejects_empty_dict(self) -> None:
        with pytest.raises(ValueError, match="at least 1 symbol"):
            rogers_satchell_vol({}, half_life=5)

    def test_rejects_missing_column(self) -> None:
        df = _ohlc_constant(10).drop(columns=["high"])
        with pytest.raises(ValueError, match="high"):
            rogers_satchell_vol({"AAA": df}, half_life=5)

    def test_rejects_nonpositive_half_life(self) -> None:
        with pytest.raises(ValueError, match="half_life"):
            rogers_satchell_vol({"AAA": _ohlc_constant(10)}, half_life=0)

    def test_rejects_nonpositive_prices(self) -> None:
        df = _ohlc_constant(10)
        df.iloc[5, df.columns.get_loc("low")] = -1.0
        with pytest.raises(ValueError, match="positive"):
            rogers_satchell_vol({"AAA": df}, half_life=5)


from eos.analytics.regime import standardise_returns


class TestStandardiseReturns:
    def _build(
        self, n_days: int, sigmas: dict[str, float], seed: int = 0,
    ) -> tuple[dict[str, pd.DataFrame], pd.DataFrame]:
        """Build OHLC where close-to-close returns are ~N(0, σ²) per name,
        with a vol frame that equals σ² exactly (perfect knowledge)."""
        rng = np.random.default_rng(seed)
        idx = pd.date_range("2020-01-01", periods=n_days, freq="D")
        ohlc = {}
        vol_data = {}
        for sym, sigma in sigmas.items():
            rets = sigma * rng.standard_normal(n_days)
            close = 100.0 * np.exp(np.cumsum(rets))
            ohlc[sym] = pd.DataFrame({
                "open": close, "high": close, "low": close, "close": close,
            }, index=idx)
            vol_data[sym] = np.full(n_days, sigma ** 2)
        vol = pd.DataFrame(vol_data, index=idx)
        return ohlc, vol

    def test_unit_cross_sectional_variance_when_vol_matches(self) -> None:
        ohlc, vol = self._build(2000, {"AAA": 0.01, "BBB": 0.02}, seed=42)
        rtn = standardise_returns(ohlc, vol)
        assert rtn["AAA"].std() == pytest.approx(1.0, abs=0.05)
        assert rtn["BBB"].std() == pytest.approx(1.0, abs=0.05)

    def test_drops_row_when_any_symbol_nan(self) -> None:
        ohlc, vol = self._build(50, {"AAA": 0.01, "BBB": 0.01}, seed=0)
        nan_date = ohlc["AAA"].index[20]
        ohlc["AAA"].loc[nan_date, "close"] = np.nan
        rtn = standardise_returns(ohlc, vol)
        assert ohlc["AAA"].index[20] not in rtn.index
        assert ohlc["AAA"].index[21] not in rtn.index

    def test_deterministic_return_value(self) -> None:
        idx = pd.date_range("2020-01-01", periods=3, freq="D")
        ohlc = {"AAA": pd.DataFrame({
            "open": [100.0, 110.0, 121.0],
            "high": [100.0, 110.0, 121.0],
            "low": [100.0, 110.0, 121.0],
            "close": [100.0, 110.0, 121.0],
        }, index=idx)}
        vol = pd.DataFrame({"AAA": [0.04, 0.04, 0.04]}, index=idx)
        rtn = standardise_returns(ohlc, vol)
        # Day 1: r = log(110/100) = 0.0953, std = sqrt(0.04) = 0.2
        assert rtn["AAA"].iloc[0] == pytest.approx(
            np.log(110.0 / 100.0) / 0.2, abs=1e-10,
        )

    def test_rejects_symbol_mismatch(self) -> None:
        ohlc, vol = self._build(20, {"AAA": 0.01}, seed=0)
        vol = vol.rename(columns={"AAA": "BBB"})
        with pytest.raises(ValueError, match="symbol"):
            standardise_returns(ohlc, vol)

    def test_raises_when_no_rows_survive(self) -> None:
        ohlc, vol = self._build(10, {"AAA": 0.01, "BBB": 0.01}, seed=0)
        ohlc["AAA"]["close"] = np.nan
        with pytest.raises(ValueError, match="no fully-populated"):
            standardise_returns(ohlc, vol)


from eos.analytics.regime import regime_statistic


def _naive_regime_statistic(
    standardised: pd.DataFrame, ewma_corr_half_life: int,
) -> pd.Series:
    """Independent oracle: scalar Python loop building Ĉ_t from scratch
    each day via the recursive EWMA update, eigendecomp via
    np.linalg.eigh, applies Σ^{-1/2} explicitly, computes ‖z‖²/N.
    No vectorisation; deliberately different code path."""
    arr = standardised.to_numpy(dtype=float)
    n_days, N = arr.shape
    if N < 2:
        raise ValueError("need N >= 2 symbols for the oracle")
    decay = float(np.exp(-np.log(2) / ewma_corr_half_life))
    # Seed with sample correlation over the first half_life days.
    seed_end = min(ewma_corr_half_life, n_days)
    C = np.corrcoef(arr[:seed_end].T)
    out = np.full(n_days, np.nan)
    eps = 1e-8
    for t in range(seed_end, n_days):
        # Through-t-1: use C as it stood after seeing data through t-1.
        evals, evecs = np.linalg.eigh(C + eps * np.eye(N))
        inv_sqrt = evecs @ np.diag(1.0 / np.sqrt(evals)) @ evecs.T
        z = inv_sqrt @ arr[t]
        out[t] = float((z * z).sum()) / N
        # Update C to incorporate today's observation for the NEXT iteration.
        # EWMA update on covariance then renormalise to correlation.
        x = arr[t]
        outer = np.outer(x, x)
        C_cov = decay * C + (1 - decay) * outer
        d = np.sqrt(np.diag(C_cov))
        C = C_cov / np.outer(d, d)
    return pd.Series(out, index=standardised.index).dropna()


class TestRegimeStatistic:
    def _build_iid_standardised(
        self, n_days: int, n_symbols: int, seed: int = 0,
    ) -> pd.DataFrame:
        rng = np.random.default_rng(seed)
        arr = rng.standard_normal((n_days, n_symbols))
        idx = pd.date_range("2020-01-01", periods=n_days, freq="D")
        cols = [f"S{i:02d}" for i in range(n_symbols)]
        return pd.DataFrame(arr, index=idx, columns=cols)

    def test_matches_naive_oracle(self) -> None:
        standardised = self._build_iid_standardised(500, 8, seed=0)
        got = regime_statistic(standardised, ewma_corr_half_life=60)
        expected = _naive_regime_statistic(standardised, ewma_corr_half_life=60)
        np.testing.assert_allclose(
            got.values, expected.values, atol=1e-10,
        )
        assert list(got.index) == list(expected.index)

    def test_iid_null_mean_near_one(self) -> None:
        standardised = self._build_iid_standardised(2000, 10, seed=42)
        w_hat = regime_statistic(standardised, ewma_corr_half_life=252)
        assert w_hat.mean() == pytest.approx(1.0, abs=0.05)

    def test_spike_on_stress_day(self) -> None:
        standardised = self._build_iid_standardised(2000, 10, seed=7)
        # Multiply all symbols by 5 on day 1500 — synthetic stress.
        standardised.iloc[1500] = standardised.iloc[1500] * 5.0
        w_hat = regime_statistic(standardised, ewma_corr_half_life=252)
        spike_day = standardised.index[1500]
        spike_value = w_hat.loc[spike_day]
        median = w_hat.median()
        assert spike_value > 3.0 * median

    def test_psd_floor_handles_degenerate(self) -> None:
        standardised = self._build_iid_standardised(500, 5, seed=0)
        # Zero out a row — simulates a "no movement" day.
        standardised.iloc[100] = 0.0
        w_hat = regime_statistic(standardised, ewma_corr_half_life=60)
        assert w_hat.notna().all()
        assert np.isfinite(w_hat.values).all()

    def test_rejects_single_symbol(self) -> None:
        standardised = self._build_iid_standardised(500, 1, seed=0)
        with pytest.raises(ValueError, match="N >= 2"):
            regime_statistic(standardised, ewma_corr_half_life=60)

    def test_rejects_insufficient_history(self) -> None:
        standardised = self._build_iid_standardised(50, 5, seed=0)
        with pytest.raises(ValueError, match="history"):
            regime_statistic(standardised, ewma_corr_half_life=100)

    def test_rejects_nonpositive_half_life(self) -> None:
        standardised = self._build_iid_standardised(500, 5, seed=0)
        with pytest.raises(ValueError, match="half_life"):
            regime_statistic(standardised, ewma_corr_half_life=0)


from typing import Any

from eos.analytics.copulas.nmvm import MVMixingDistribution
from eos.analytics.regime import RegimeCalibration


def _mixing_3() -> MVMixingDistribution:
    return MVMixingDistribution(
        w_values=np.array([0.3, 1.0, 3.0]),
        pi_values=np.array([0.2, 0.7, 0.1]),
    )


def _w_hat_series(n: int = 100) -> pd.Series:
    idx = pd.date_range("2020-01-01", periods=n, freq="D")
    return pd.Series(np.linspace(0.5, 1.5, n), index=idx)


def _posterior_probs(n: int = 100, m: int = 3) -> pd.DataFrame:
    idx = pd.date_range("2020-01-01", periods=n, freq="D")
    return pd.DataFrame(np.full((n, m), 1.0 / m), index=idx)


def _valid_calibration(**overrides: Any) -> RegimeCalibration:
    """Build a valid RegimeCalibration that can be perturbed."""
    n = 100
    defaults = dict(
        mixing=_mixing_3(),
        w_hat=_w_hat_series(n),
        posterior_probs=_posterior_probs(n, m=3),
        log_likelihood=-50.0,
        bic=110.0,
        converged=True,
        n_iter=42,
        symbols=("AAA", "BBB", "CCC"),
        date_range=(pd.Timestamp("2020-01-01"), pd.Timestamp("2020-04-09")),
        m=3,
        rs_half_life=5,
        ewma_corr_half_life=252,
    )
    defaults.update(overrides)
    return RegimeCalibration(**defaults)


class TestRegimeCalibration:
    def test_valid_construction(self) -> None:
        cal = _valid_calibration()
        assert cal.m == 3
        assert cal.converged is True

    def test_regime_assignments_property(self) -> None:
        cal = _valid_calibration()
        assignments = cal.regime_assignments
        assert (assignments == 0).all()

    def test_rejects_non_datetime_index(self) -> None:
        with pytest.raises(ValueError, match="DatetimeIndex"):
            _valid_calibration(w_hat=pd.Series([0.5, 1.0, 1.5]))

    def test_rejects_non_monotone_index(self) -> None:
        idx = pd.DatetimeIndex(["2020-01-01", "2020-01-03", "2020-01-02"])
        bad = pd.Series([0.5, 1.0, 1.5], index=idx)
        posterior = pd.DataFrame(np.full((3, 3), 1 / 3), index=idx)
        with pytest.raises(ValueError, match="monoton"):
            _valid_calibration(w_hat=bad, posterior_probs=posterior)

    def test_rejects_posterior_shape_mismatch_cols(self) -> None:
        with pytest.raises(ValueError, match="m"):
            _valid_calibration(posterior_probs=_posterior_probs(100, m=2))

    def test_rejects_posterior_shape_mismatch_rows(self) -> None:
        with pytest.raises(ValueError, match="len"):
            _valid_calibration(posterior_probs=_posterior_probs(50, m=3))

    def test_rejects_posterior_rows_not_summing_to_one(self) -> None:
        posterior = _posterior_probs(100, m=3)
        posterior.iloc[10] = 0.0
        with pytest.raises(ValueError, match="sum"):
            _valid_calibration(posterior_probs=posterior)

    def test_rejects_invalid_m(self) -> None:
        mix = MVMixingDistribution(
            w_values=np.array([0.5, 1.0, 2.0]),
            pi_values=np.array([0.3, 0.4, 0.3]),
        )
        with pytest.raises(ValueError, match="m"):
            _valid_calibration(mixing=mix, m=5)

    def test_rejects_nonpositive_half_lives(self) -> None:
        with pytest.raises(ValueError, match="half_life"):
            _valid_calibration(rs_half_life=0)
        with pytest.raises(ValueError, match="half_life"):
            _valid_calibration(ewma_corr_half_life=-1)

    def test_rejects_inverted_date_range(self) -> None:
        with pytest.raises(ValueError, match="date_range"):
            _valid_calibration(
                date_range=(pd.Timestamp("2020-12-31"), pd.Timestamp("2020-01-01")),
            )

    def test_rejects_empty_symbols(self) -> None:
        with pytest.raises(ValueError, match="symbols"):
            _valid_calibration(symbols=())


from eos.analytics.regime import fit_regime_mixture


class TestFitRegimeMixture:
    def _draw_mixture(
        self, n: int, w: np.ndarray, pi: np.ndarray,
        var_factor: float = 0.05, seed: int = 0,
    ) -> pd.Series:
        """Draw n samples from a known mixture with means=w, vars=var_factor·w²,
        weights=pi. Returns a pd.Series indexed by date."""
        rng = np.random.default_rng(seed)
        m = len(w)
        components = rng.choice(m, size=n, p=pi)
        means = w[components]
        stds = np.sqrt(var_factor * w[components] ** 2)
        samples = means + stds * rng.standard_normal(n)
        idx = pd.date_range("2020-01-01", periods=n, freq="D")
        return pd.Series(samples, index=idx)

    def test_parameter_recovery_m3(self) -> None:
        w_true = np.array([0.3, 1.0, 3.0])
        pi_true = np.array([0.2, 0.7, 0.1])
        samples = self._draw_mixture(5000, w_true, pi_true, seed=0)
        mixing, _diag = fit_regime_mixture(samples, m=3, random_state=0)
        # After pinning, w[k_pin]=1.0 where k_pin = argmax(pi).
        # True π[1] is largest → w[1] should be 1.0 exactly.
        assert mixing.w_values[1] == 1.0
        # Sorted ascending → w[0] < w[1] < w[2].
        assert mixing.w_values[0] < mixing.w_values[1] < mixing.w_values[2]
        # Relative w-spacing should be near truth (truth was already pinned).
        np.testing.assert_allclose(mixing.w_values, w_true, atol=0.15)
        np.testing.assert_allclose(mixing.pi_values, pi_true, atol=0.05)

    def test_pinning_at_argmax_pi(self) -> None:
        # Pi peaks at a different component than the median-w one.
        w_true = np.array([0.3, 1.0, 3.0])
        pi_true = np.array([0.6, 0.3, 0.1])  # argmax is index 0
        samples = self._draw_mixture(5000, w_true, pi_true, seed=1)
        mixing, _ = fit_regime_mixture(samples, m=3, random_state=0)
        # Argmax(pi) component gets w=1.0; since post-sort the argmax
        # might be at a different index, check that the value at
        # argmax(pi_values) equals 1.0.
        k_pin = int(np.argmax(mixing.pi_values))
        assert mixing.w_values[k_pin] == 1.0

    def test_components_sorted_ascending(self) -> None:
        w_true = np.array([0.3, 1.0, 3.0])
        pi_true = np.array([0.2, 0.7, 0.1])
        samples = self._draw_mixture(2000, w_true, pi_true, seed=0)
        mixing, _ = fit_regime_mixture(samples, m=3, random_state=0)
        assert list(mixing.w_values) == sorted(mixing.w_values.tolist())

    def test_posterior_rows_sum_to_one(self) -> None:
        w_true = np.array([0.3, 1.0, 3.0])
        pi_true = np.array([0.2, 0.7, 0.1])
        samples = self._draw_mixture(1000, w_true, pi_true, seed=0)
        _, diag = fit_regime_mixture(samples, m=3, random_state=0)
        row_sums = diag["posterior_probs"].sum(axis=1)
        np.testing.assert_allclose(row_sums.values, 1.0, atol=1e-10)

    def test_returns_diagnostic_keys(self) -> None:
        samples = self._draw_mixture(500, np.array([0.3, 1.0, 3.0]),
                                     np.array([0.2, 0.7, 0.1]), seed=0)
        _, diag = fit_regime_mixture(samples, m=3, random_state=0)
        assert set(diag.keys()) == {
            "log_likelihood", "bic", "converged", "n_iter", "posterior_probs",
        }

    @pytest.mark.parametrize("m", [2, 4])
    def test_m2_and_m4_construct_valid_mixing(self, m: int) -> None:
        w_true = np.array([0.5, 1.0, 2.0, 4.0][:m])
        pi_true = np.full(m, 1.0 / m)
        samples = self._draw_mixture(2000, w_true, pi_true, seed=0)
        mixing, _ = fit_regime_mixture(samples, m=m, random_state=0)
        assert mixing.m == m

    def test_bic_prefers_true_m_over_under_fit(self) -> None:
        w_true = np.array([0.3, 1.0, 3.0])
        pi_true = np.array([0.2, 0.7, 0.1])
        samples = self._draw_mixture(5000, w_true, pi_true, seed=0)
        _, diag_3 = fit_regime_mixture(samples, m=3, random_state=0)
        _, diag_2 = fit_regime_mixture(samples, m=2, random_state=0)
        # Under-fit should have worse (higher) BIC than the true m.
        assert diag_3["bic"] < diag_2["bic"]

    def test_rejects_invalid_m(self) -> None:
        samples = self._draw_mixture(500, np.array([0.3, 1.0, 3.0]),
                                     np.array([0.2, 0.7, 0.1]), seed=0)
        with pytest.raises(ValueError, match="m"):
            fit_regime_mixture(samples, m=1, random_state=0)
        with pytest.raises(ValueError, match="m"):
            fit_regime_mixture(samples, m=5, random_state=0)

    def test_rejects_too_few_samples(self) -> None:
        idx = pd.date_range("2020-01-01", periods=20, freq="D")
        samples = pd.Series(np.linspace(0.5, 1.5, 20), index=idx)
        with pytest.raises(ValueError, match="50"):
            fit_regime_mixture(samples, m=3, random_state=0)

    def test_rejects_nan_inf(self) -> None:
        idx = pd.date_range("2020-01-01", periods=200, freq="D")
        bad = pd.Series(np.full(200, 1.0), index=idx)
        bad.iloc[10] = np.nan
        with pytest.raises(ValueError, match="finite"):
            fit_regime_mixture(bad, m=3, random_state=0)


from eos.analytics.regime import calibrate_regime


def _build_synth_universe(
    n_days: int = 1500, n_symbols: int = 10,
    stress_start: int = 750, stress_factor: float = 3.0,
    seed: int = 0,
) -> dict[str, pd.DataFrame]:
    """Build OHLC dict with a known mid-stream vol shift."""
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2020-01-01", periods=n_days, freq="D")
    base_sigma = 0.01
    ohlc = {}
    for i in range(n_symbols):
        sigmas = np.where(
            np.arange(n_days) >= stress_start,
            base_sigma * stress_factor,
            base_sigma,
        )
        rets = sigmas * rng.standard_normal(n_days)
        close = 100.0 * np.exp(np.cumsum(rets))
        intraday = np.abs(rng.standard_normal(n_days)) * sigmas
        high = close * (1.0 + intraday)
        low = close * (1.0 - intraday)
        open_ = np.concatenate(([close[0]], close[:-1]))
        ohlc[f"S{i:02d}"] = pd.DataFrame({
            "open": open_, "high": high, "low": low, "close": close,
        }, index=idx)
    return ohlc


class TestCalibrateRegime:
    def test_end_to_end_recovers_stress_regime(self) -> None:
        ohlc = _build_synth_universe(n_days=1500, n_symbols=10, seed=0)
        cal = calibrate_regime(ohlc, m=3, random_state=0)
        assert isinstance(cal, RegimeCalibration)
        assert cal.m == 3
        # The high-vol regime should have w_max > 1.5
        # (a 3× vol shift produces a meaningful high-w state).
        assert float(np.max(cal.mixing.w_values)) > 1.5

    def test_metadata_correct(self) -> None:
        ohlc = _build_synth_universe(n_days=500, n_symbols=5, seed=0)
        cal = calibrate_regime(
            ohlc, m=3, rs_half_life=7, ewma_corr_half_life=100,
            random_state=42,
        )
        assert cal.symbols == tuple(sorted(ohlc.keys()))
        assert cal.m == 3
        assert cal.rs_half_life == 7
        assert cal.ewma_corr_half_life == 100
        # date_range is the actual fit window from w_hat.
        assert cal.date_range[0] == cal.w_hat.index[0]
        assert cal.date_range[1] == cal.w_hat.index[-1]

    def test_reproducibility(self) -> None:
        ohlc = _build_synth_universe(n_days=500, n_symbols=5, seed=0)
        cal1 = calibrate_regime(ohlc, m=3, random_state=0)
        cal2 = calibrate_regime(ohlc, m=3, random_state=0)
        np.testing.assert_array_equal(cal1.mixing.w_values, cal2.mixing.w_values)
        np.testing.assert_array_equal(cal1.mixing.pi_values, cal2.mixing.pi_values)
        assert cal1.bic == cal2.bic
        assert cal1.n_iter == cal2.n_iter

    def test_mixing_is_consumable_by_NMVMCopula(self) -> None:
        """Smoke: the typed contract with Spec A holds."""
        from eos.analytics.copulas.nmvm import NMVMCopula
        ohlc = _build_synth_universe(n_days=500, n_symbols=5, seed=0)
        cal = calibrate_regime(ohlc, m=3, random_state=0)
        copula = NMVMCopula.from_bivariate(
            rho=0.5,
            gamma=np.array([-0.3, -0.3]),
            mixing=cal.mixing,
        )
        # Just sample a few points — no assertions on values.
        u = copula.sample(100, np.random.default_rng(0))
        assert u.shape == (100, 2)


from eos.analytics.regime import (
    DEFAULT_STRESS_PERIODS,
    stress_period_coverage,
)


def _hand_built_calibration(
    n_days: int = 300, stress_days: range | None = None, m: int = 3,
) -> RegimeCalibration:
    """Build a RegimeCalibration where specific days are MAP-assigned to
    regime 2 (the stress regime). All other days are MAP-assigned to
    regime 1."""
    idx = pd.date_range("2020-01-01", periods=n_days, freq="D")
    w_hat = pd.Series(np.linspace(0.5, 1.5, n_days), index=idx)
    posterior = pd.DataFrame(
        np.zeros((n_days, m)), index=idx, columns=list(range(m)),
    )
    posterior.iloc[:, 1] = 0.99
    posterior.iloc[:, 0] = 0.005
    posterior.iloc[:, 2] = 0.005
    if stress_days is not None:
        for d in stress_days:
            posterior.iloc[d, :] = [0.005, 0.005, 0.99]
    return RegimeCalibration(
        mixing=MVMixingDistribution(
            w_values=np.array([0.3, 1.0, 3.0]),
            pi_values=np.array([0.2, 0.7, 0.1]),
        ),
        w_hat=w_hat,
        posterior_probs=posterior,
        log_likelihood=-50.0,
        bic=110.0,
        converged=True,
        n_iter=10,
        symbols=("AAA", "BBB", "CCC"),
        date_range=(idx[0], idx[-1]),
        m=m,
        rs_half_life=5,
        ewma_corr_half_life=100,
    )


class TestStressPeriodCoverage:
    def test_returns_six_rows_for_default_periods(self) -> None:
        cal = _hand_built_calibration(n_days=300)
        out = stress_period_coverage(cal)
        assert len(out) == 6
        assert set(out.columns) >= {
            "start", "end", "n_days", "stress_coverage", "mean_posterior",
        }

    def test_empty_window_yields_zero_days(self) -> None:
        cal = _hand_built_calibration(n_days=300)
        # Date range way outside the calibration window.
        out = stress_period_coverage(
            cal, stress_periods=[("1999-01-01", "1999-12-31")],
        )
        assert out.iloc[0]["n_days"] == 0
        assert out.iloc[0]["stress_coverage"] == 0.0

    def test_full_coverage_when_window_matches_stress_days(self) -> None:
        # Days 50-100 are MAP-assigned to regime 2 (stress).
        cal = _hand_built_calibration(
            n_days=300, stress_days=range(50, 101),
        )
        start = cal.w_hat.index[50].strftime("%Y-%m-%d")
        end = cal.w_hat.index[100].strftime("%Y-%m-%d")
        out = stress_period_coverage(
            cal, stress_periods=[(start, end)],
        )
        assert out.iloc[0]["n_days"] == 51
        assert out.iloc[0]["stress_coverage"] == 1.0

    def test_explicit_stress_regime_index(self) -> None:
        cal = _hand_built_calibration(
            n_days=300, stress_days=range(50, 101),
        )
        # Ask for coverage of regime 0 (calm) instead.
        start = cal.w_hat.index[10].strftime("%Y-%m-%d")
        end = cal.w_hat.index[40].strftime("%Y-%m-%d")
        out = stress_period_coverage(
            cal, stress_periods=[(start, end)], stress_regime=0,
        )
        # Days 10-40 have MAP=1, not 0. Coverage of 0 should be 0.
        assert out.iloc[0]["stress_coverage"] == 0.0

    def test_default_stress_periods_constant_has_six_entries(self) -> None:
        assert len(DEFAULT_STRESS_PERIODS) == 6
        for entry in DEFAULT_STRESS_PERIODS:
            assert len(entry) == 2
            # Confirms they're parseable as dates.
            pd.Timestamp(entry[0])
            pd.Timestamp(entry[1])


from eos.analytics.regime import compare_m


class TestCompareM:
    def test_returns_three_rows_for_default(self) -> None:
        ohlc = _build_synth_universe(n_days=1000, n_symbols=8, seed=0)
        out = compare_m(ohlc, random_state=0)
        assert len(out) == 3
        assert set(out.columns) >= {
            "log_likelihood", "bic", "converged", "n_iter",
            "smallest_pi", "w_range",
        }
        assert list(out.index) == [2, 3, 4]

    def test_bic_matches_individual_fit(self) -> None:
        ohlc = _build_synth_universe(n_days=1000, n_symbols=8, seed=0)
        out = compare_m(ohlc, m_values=[3], random_state=0)
        cal = calibrate_regime(ohlc, m=3, random_state=0)
        assert out.loc[3, "bic"] == pytest.approx(cal.bic, abs=1e-10)
        assert out.loc[3, "log_likelihood"] == pytest.approx(
            cal.log_likelihood, abs=1e-10,
        )

    def test_w_range_max_over_min(self) -> None:
        ohlc = _build_synth_universe(n_days=1000, n_symbols=8, seed=0)
        out = compare_m(ohlc, m_values=[3], random_state=0)
        cal = calibrate_regime(ohlc, m=3, random_state=0)
        expected_range = (
            float(np.max(cal.mixing.w_values))
            / float(np.min(cal.mixing.w_values))
        )
        assert out.loc[3, "w_range"] == pytest.approx(expected_range, abs=1e-10)

    def test_smallest_pi(self) -> None:
        ohlc = _build_synth_universe(n_days=1000, n_symbols=8, seed=0)
        out = compare_m(ohlc, m_values=[3], random_state=0)
        cal = calibrate_regime(ohlc, m=3, random_state=0)
        assert out.loc[3, "smallest_pi"] == pytest.approx(
            float(np.min(cal.mixing.pi_values)), abs=1e-10,
        )
