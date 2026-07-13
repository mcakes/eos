"""Rosenblatt goodness-of-fit: does it pass a correct model and reject a wrong one?

Size and power, essentially. A test that never rejects is useless and one that
always rejects is worse, so both directions get pinned here.
"""
from __future__ import annotations

import math
from collections.abc import Iterator

import numpy as np
import pandas as pd
import pytest
from scipy.stats import kstest, norm

from eos.analytics.copulas.base import BivariateCopula
from eos.analytics.copulas.clayton import ClaytonCopula
from eos.analytics.copulas.gaussian import GaussianCopula
from eos.analytics.copulas.rosenblatt import rosenblatt
from eos.analytics.copulas.student_t import StudentTCopula
from eos.analytics.density.pairwise import BivariateDensityForecast
from eos.analytics.evaluation.copula_gof import (
    GofTest,
    RosenblattGOF,
    marginal_pit,
    omnibus_pit,
    pit_histogram,
    rosenblatt_gof,
    rosenblatt_pit_path,
)

N = 4000
ALPHA = 0.01   # reject only on strong evidence, so "it passed" is not luck


def _z_from(copula: BivariateCopula, n: int = N, seed: int = 0) -> np.ndarray:
    """Draw from `copula` and Rosenblatt-transform under the *same* copula."""
    rng = np.random.default_rng(seed)
    return rosenblatt(copula, copula.sample(n, rng))


def _p_values(gof: RosenblattGOF) -> list[float]:
    return [
        gof.uniformity_z1.p_value,
        gof.uniformity_z2.p_value,
        gof.omnibus.p_value,
        gof.independence.p_value,
        gof.berkowitz.p_value,
    ]


class TestSizeCorrectModelPasses:
    """A correctly specified copula must survive every test in the panel."""

    @pytest.mark.parametrize(
        "copula",
        [
            GaussianCopula(rho=0.6),
            GaussianCopula(rho=-0.3),
            StudentTCopula(rho=0.5, df=5.0),
            ClaytonCopula(theta=2.0),
        ],
        ids=["gaussian_pos", "gaussian_neg", "student_t", "clayton"],
    )
    def test_no_test_rejects(self, copula: BivariateCopula) -> None:
        gof = rosenblatt_gof(_z_from(copula))
        assert gof.n == N
        assert min(_p_values(gof)) > ALPHA

    def test_rosenblatt_output_is_uniform(self) -> None:
        z = _z_from(GaussianCopula(rho=0.7), seed=3)
        assert kstest(z[:, 0], "uniform").pvalue > ALPHA
        assert kstest(z[:, 1], "uniform").pvalue > ALPHA

    def test_omnibus_pit_is_uniform_under_the_null(self) -> None:
        s = omnibus_pit(_z_from(StudentTCopula(rho=0.4, df=8.0), seed=5))
        assert kstest(s, "uniform").pvalue > ALPHA


class TestPowerWrongModelRejected:
    def test_wrong_rho_is_caught_by_independence(self) -> None:
        """Data from rho=0.7, scored against near-independence. Each column of z
        stays uniform on its own; the dependence is what leaks."""
        rng = np.random.default_rng(11)
        uv = GaussianCopula(rho=0.7).sample(N, rng)
        gof = rosenblatt_gof(rosenblatt(GaussianCopula(rho=0.05), uv))
        assert gof.independence.p_value < 1e-6

    def test_gaussian_cannot_impersonate_clayton_at_matched_kendall_tau(self) -> None:
        """The headline case. Clayton(2) has Kendall tau = 0.5, and the Gaussian
        copula with rho = sin(pi*tau/2) has the same tau — rank correlation alone
        cannot tell them apart. Squaring the normal scores is what makes the
        missing lower-tail dependence visible.
        """
        theta = 2.0
        tau = theta / (theta + 2.0)
        rho_matched = math.sin(math.pi * tau / 2.0)

        rng = np.random.default_rng(17)
        uv = ClaytonCopula(theta=theta).sample(N, rng)
        gof = rosenblatt_gof(rosenblatt(GaussianCopula(rho=rho_matched), uv))

        assert gof.omnibus.p_value < 1e-3
        # z1 = u1 is untouched by the copula, so it still passes. That asymmetry
        # is the point: a passing z1 is not evidence of anything.
        assert gof.uniformity_z1.p_value > ALPHA

    def test_tail_dependence_mismatch_is_caught(self) -> None:
        """Student-t data scored under a Gaussian copula of the same rho: same
        linear correlation, no tail dependence."""
        rng = np.random.default_rng(23)
        uv = StudentTCopula(rho=0.5, df=3.0).sample(N, rng)
        gof = rosenblatt_gof(rosenblatt(GaussianCopula(rho=0.5), uv))
        assert gof.omnibus.p_value < 1e-3


class TestBerkowitzSeesTime:
    def test_iid_uniforms_pass(self) -> None:
        gof = rosenblatt_gof(_z_from(GaussianCopula(rho=0.4), seed=31))
        assert gof.berkowitz.p_value > ALPHA

    def test_edf_tests_cannot_see_ordering_but_berkowitz_can(self) -> None:
        """Why Berkowitz is in the panel at all.

        Reorder a *correct* sample — same numbers, sorted by z1 — and every EDF
        statistic is unchanged to the last bit, because each is a function of
        the order statistics alone. The sample is still perfectly uniform and
        still perfectly independent across components; only time is broken. That
        is precisely the state a mis-specified volatility model leaves behind,
        and Berkowitz is the only test here that notices.
        """
        z = _z_from(GaussianCopula(rho=0.4), seed=43)
        baseline = rosenblatt_gof(z)
        reordered = rosenblatt_gof(z[np.argsort(z[:, 0])])

        for name in ("uniformity_z1", "uniformity_z2", "omnibus", "independence"):
            before: GofTest = getattr(baseline, name)
            after: GofTest = getattr(reordered, name)
            assert after.statistic == pytest.approx(before.statistic, rel=1e-9)
            assert after.p_value == pytest.approx(before.p_value, rel=1e-9)

        assert baseline.berkowitz.p_value > ALPHA
        assert reordered.berkowitz.p_value < 1e-6

    def test_autocorrelated_pits_are_rejected(self) -> None:
        """A stationary AR(1) in normal space: uniform margins, wrong dynamics."""
        rng = np.random.default_rng(37)
        phi = 0.6
        eta = np.empty(N)
        eta[0] = rng.standard_normal()
        for t in range(1, N):
            eta[t] = phi * eta[t - 1] + math.sqrt(1.0 - phi**2) * rng.standard_normal()

        gof = rosenblatt_gof(np.column_stack([norm.cdf(eta), rng.uniform(size=N)]))
        assert gof.berkowitz.p_value < 1e-6


class TestOmnibusPit:
    def test_shape_and_range(self) -> None:
        s = omnibus_pit(_z_from(GaussianCopula(rho=0.2), n=200, seed=2))
        assert s.shape == (200,)
        assert np.all((s >= 0.0) & (s <= 1.0))

    def test_boundary_values_stay_finite(self) -> None:
        """h-functions really do return exactly 0 and 1; the clip must hold."""
        z = np.column_stack([
            np.linspace(0.0, 1.0, 50), np.linspace(1.0, 0.0, 50),
        ])
        assert np.isfinite(omnibus_pit(z)).all()


class TestPitHistogram:
    def test_counts_and_expectation(self) -> None:
        rng = np.random.default_rng(41)
        hist = pit_histogram(rng.uniform(size=1000), bins=10)
        assert list(hist.columns) == ["bin_left", "bin_right", "count", "expected"]
        assert len(hist) == 10
        assert hist["count"].sum() == 1000
        assert hist["expected"].eq(100.0).all()

    def test_endpoints_are_binned_not_dropped(self) -> None:
        hist = pit_histogram(np.array([0.0, 1.0, 0.5]), bins=2)
        assert hist["count"].sum() == 3

    @pytest.mark.parametrize(
        ("values", "bins", "match"),
        [
            (np.zeros((3, 2)), 10, "1-D"),
            (np.array([]), 10, "non-empty"),
            (np.array([0.5, np.nan]), 10, "finite"),
            (np.array([0.5, 1.5]), 10, r"\[0, 1\]"),
            (np.array([0.5]), 0, "bins must be positive"),
        ],
    )
    def test_validation(self, values: np.ndarray, bins: int, match: str) -> None:
        with pytest.raises(ValueError, match=match):
            pit_histogram(values, bins=bins)


class TestRosenblattGofValidation:
    @pytest.mark.parametrize(
        ("z", "match"),
        [
            (np.full((30, 3), 0.5), r"shape \(n, 2\)"),
            (np.full((30, 2), np.nan), "finite"),
            (np.full((30, 2), 1.5), r"\[0, 1\]"),
            (np.full((5, 2), 0.5), "at least 20 observations"),
        ],
    )
    def test_rejects_bad_input(self, z: np.ndarray, match: str) -> None:
        with pytest.raises(ValueError, match=match):
            rosenblatt_gof(z)

    def test_degenerate_series_raises(self) -> None:
        with pytest.raises(ValueError, match="degenerate"):
            rosenblatt_gof(np.full((50, 2), 0.5))

    def test_to_frame(self) -> None:
        frame = rosenblatt_gof(_z_from(GaussianCopula(rho=0.3), seed=7)).to_frame()
        assert list(frame.columns) == ["test", "statistic", "p_value"]
        assert set(frame["test"]) == {
            "uniformity_z1", "uniformity_z2", "omnibus", "independence", "berkowitz",
        }


def _forecast(copula: BivariateCopula) -> BivariateDensityForecast:
    return BivariateDensityForecast(
        symbol_a="A", symbol_b="B", mu_a=0.0, mu_b=0.0,
        sigma_a=1.0, sigma_b=1.0, copula=copula,
    )


class TestMarginalPit:
    def test_an_observation_at_the_mean_sits_at_the_median(self) -> None:
        forecast = BivariateDensityForecast(
            symbol_a="A", symbol_b="B", mu_a=0.01, mu_b=-0.02,
            sigma_a=0.1, sigma_b=0.2, copula=GaussianCopula(rho=0.5),
        )
        pit = marginal_pit(forecast, np.array([0.01, -0.02]))
        assert pit == pytest.approx([0.5, 0.5])

    def test_is_positional(self) -> None:
        u, v = marginal_pit(_forecast(GaussianCopula(rho=0.5)), np.array([-1.0, 1.0]))
        assert u < 0.5 < v

    @pytest.mark.parametrize(
        ("observation", "match"),
        [
            (np.zeros(3), "length 2"),
            (np.array([0.0, np.nan]), "finite"),
        ],
    )
    def test_validation(self, observation: np.ndarray, match: str) -> None:
        with pytest.raises(ValueError, match=match):
            marginal_pit(_forecast(GaussianCopula(rho=0.5)), observation)


class _ConstantDensityForecaster:
    """Minimal DensityPathForecaster: the same density at every step. Enough to
    drive the path helper without dragging a GARCH fit into the test."""

    def __init__(self, density: BivariateDensityForecast) -> None:
        self._density = density

    def forecast_path(
        self, fit: object, observations: pd.DataFrame,
    ) -> Iterator[tuple[pd.Timestamp, BivariateDensityForecast]]:
        for ts in observations.index:
            yield ts, self._density


class _Fit:
    symbol_a = "A"
    symbol_b = "B"
    n_obs = 0


class TestRosenblattPitPath:
    def _returns(self, copula: BivariateCopula, seed: int) -> pd.DataFrame:
        """Returns whose true density is standard-normal margins glued by
        `copula` — which is exactly what `_forecast(copula)` predicts."""
        rng = np.random.default_rng(seed)
        return pd.DataFrame(
            norm.ppf(copula.sample(N, rng)),
            index=pd.date_range("2020-01-01", periods=N, freq="B", name="date"),
            columns=["A", "B"],
        )

    def test_correct_density_is_not_rejected(self) -> None:
        truth = GaussianCopula(rho=0.6)
        returns = self._returns(truth, seed=53)
        z = rosenblatt_pit_path(
            returns,
            forecaster=_ConstantDensityForecaster(_forecast(truth)),
            fit=_Fit(),
        )
        assert list(z.columns) == ["z1", "z2"]
        assert z.index.equals(returns.index)
        assert min(_p_values(rosenblatt_gof(z.to_numpy()))) > ALPHA

    def test_wrong_copula_is_rejected(self) -> None:
        returns = self._returns(ClaytonCopula(theta=3.0), seed=59)
        z = rosenblatt_pit_path(
            returns,
            forecaster=_ConstantDensityForecaster(_forecast(GaussianCopula(rho=0.6))),
            fit=_Fit(),
        )
        assert rosenblatt_gof(z.to_numpy()).omnibus.p_value < 1e-3

    def test_rejects_non_bivariate_input(self) -> None:
        frame = pd.DataFrame(np.zeros((10, 3)), columns=["A", "B", "C"])
        with pytest.raises(ValueError, match="exactly 2 columns"):
            rosenblatt_pit_path(
                frame,
                forecaster=_ConstantDensityForecaster(
                    _forecast(GaussianCopula(rho=0.1))
                ),
                fit=_Fit(),
            )


def test_gof_test_is_a_plain_pair() -> None:
    test = GofTest(statistic=1.0, p_value=0.5)
    assert (test.statistic, test.p_value) == (1.0, 0.5)
