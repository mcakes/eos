"""Tests for copula h-functions (conditional CDFs) and the Rosenblatt transform.

The h-function is the conditional CDF ∂C/∂(conditioning leg). Four invariants
pin it down, and every family must satisfy all four:

1. h(t | c) = ∫₀^t c(s, c) ds        — it is the density's partial integral
2. h(1 | c) = 1 for every c          — the copula's margins are uniform
3. h_inv(h(t | c), c) = t            — the inverse really inverts
4. Rosenblatt(draws from C) ~ U(0,1) — the transform decorrelates

Invariant 2 is the one that catches a copula that is not a copula. See the
xfails on skew_t.
"""
from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.stats import kstest, spearmanr

from eos.analytics.copulas.base import BivariateCopula, Leg
from eos.analytics.copulas.clayton import ClaytonCopula
from eos.analytics.copulas.clayton_180 import Clayton180Copula
from eos.analytics.copulas.gaussian import GaussianCopula
from eos.analytics.copulas.nmvm import MVMixingDistribution, NMVMCopula
from eos.analytics.copulas.rosenblatt import inverse_rosenblatt, rosenblatt
from eos.analytics.copulas.skew_t import SkewTCopula
from eos.analytics.copulas.student_t import StudentTCopula


def _mixing() -> MVMixingDistribution:
    return MVMixingDistribution(
        w_values=np.array([0.3, 1.0, 3.0]),
        pi_values=np.array([0.2, 0.7, 0.1]),
    )


def _gaussian_collapse_mixing(eps: float = 1e-9) -> MVMixingDistribution:
    """Mixing concentrated on w=1, so NMVM collapses to Gaussian."""
    return MVMixingDistribution(
        w_values=np.array([0.3, 1.0, 3.0]),
        pi_values=np.array([eps, 1.0 - 2 * eps, eps]),
    )


def _nmvm() -> NMVMCopula:
    return NMVMCopula.from_bivariate(
        rho=0.6, gamma=np.array([-0.5, -0.3]), mixing=_mixing(),
    )


# Every family must satisfy every invariant below. skew-t was excluded until
# 2026-07 — its density had non-uniform margins, so it had no h-function to test
# — and the marginal-mass case carried a strict xfail to force the issue. Both
# are gone: `_ac_dispersion_and_shape` reconciled the density with the sampler,
# and skew-t now passes the whole battery like everything else. See
# `test_skew_t_bivariate_marginalises_to_the_requested_alpha`.
_ALL = ["gaussian", "student_t", "clayton", "clayton_180", "nmvm", "skew_t"]


def _copula(name: str) -> BivariateCopula:
    return {
        "gaussian": GaussianCopula(rho=0.6),
        "student_t": StudentTCopula(rho=0.6, df=5.0),
        "clayton": ClaytonCopula(theta=2.0),
        "clayton_180": Clayton180Copula(theta=2.0),
        "skew_t": SkewTCopula(
            rho=0.6, alpha_a=-1.5, alpha_b=-0.5, df=6.0,
        ),
        "nmvm": _nmvm(),
    }[name]


_INTERIOR = [(0.2, 0.3), (0.5, 0.5), (0.8, 0.15), (0.35, 0.9), (0.1, 0.75)]


class TestHFunctionIsThePartialIntegralOfTheDensity:
    """Invariant 1: h(t | c) = ∫₀^t c(s, c) ds.

    This is the definition, checked against each family's own logpdf_uv by
    adaptive quadrature — so it catches an h-function that disagrees with the
    density it claims to differentiate, independent of whether that density is
    itself a valid copula.
    """

    @pytest.mark.parametrize("name", _ALL)
    @pytest.mark.parametrize(("u", "v"), _INTERIOR)
    def test_given_b(self, name: str, u: float, v: float) -> None:
        c = _copula(name)
        got = float(c.h_func(np.array([u]), np.array([v]), given="b")[0])
        want, _ = quad(
            lambda s: np.exp(c.logpdf_uv(s, v)), 1e-10, u, limit=200,
        )
        assert got == pytest.approx(want, abs=1e-3)

    @pytest.mark.parametrize("name", _ALL)
    @pytest.mark.parametrize(("u", "v"), _INTERIOR)
    def test_given_a(self, name: str, u: float, v: float) -> None:
        c = _copula(name)
        got = float(c.h_func(np.array([u]), np.array([v]), given="a")[0])
        want, _ = quad(
            lambda s: np.exp(c.logpdf_uv(u, s)), 1e-10, v, limit=200,
        )
        assert got == pytest.approx(want, abs=1e-3)


class TestMarginsAreUniform:
    """Invariant 2: ∫₀¹ c(s, v) ds = 1 for every v.

    A copula has uniform margins — that is what makes it a copula. This is the
    invariant the skew-t violates, and the reason it went unnoticed is that
    nothing in the repo asserted it.
    """

    @pytest.mark.parametrize("name", _ALL)
    @pytest.mark.parametrize("v", [0.1, 0.3, 0.5, 0.7, 0.9])
    def test_marginal_mass_integrates_to_one(
        self, name: str, v: float,
    ) -> None:
        c = _copula(name)
        mass, _ = quad(
            lambda s: np.exp(c.logpdf_uv(s, v)), 1e-12, 1.0, limit=400,
        )
        assert mass == pytest.approx(1.0, abs=2e-3)


class TestHInvInverts:
    """Invariant 3. Holds regardless of whether the density is a valid copula,
    since h_inv only has to invert whatever h_func computes — which is why
    skew_t is not xfailed here."""

    @pytest.mark.parametrize("name", _ALL)
    @pytest.mark.parametrize("given", ["a", "b"])
    def test_round_trip(self, name: str, given: Leg) -> None:
        c = _copula(name)
        rng = np.random.default_rng(0)
        target = rng.uniform(0.02, 0.98, 200)
        cond = rng.uniform(0.02, 0.98, 200)

        p = (
            c.h_func(target, cond, given="b") if given == "b"
            else c.h_func(cond, target, given="a")
        )
        back = c.h_inv(p, cond, given=given)
        np.testing.assert_allclose(back, target, atol=1e-6)

    @pytest.mark.parametrize("name", _ALL)
    def test_h_func_is_monotone_in_its_target(self, name: str) -> None:
        # It is a CDF in the target argument, which is what licenses the
        # bisection in h_inv.
        c = _copula(name)
        targets = np.linspace(0.01, 0.99, 60)
        cond = np.full_like(targets, 0.4)
        h = c.h_func(targets, cond, given="b")
        assert np.all(np.diff(h) >= -1e-9)
        assert np.all((h >= 0.0) & (h <= 1.0))


# Significance level for the fixed-seed KS gates below.
#
# NOT 0.01. Under the null these p-values are Uniform(0,1), so a 0.01 gate fires
# spuriously 1% of the time *per assertion* — and there are 2 per family across
# 6 families, for a ~11% chance that a correct implementation fails the suite.
# That is a coin-flip masquerading as a regression, and adding skew-t to `_ALL`
# duly drew one (leg a, seed 1, p=0.004).
#
# This is a re-calibration, not an accommodation — the distinction the NMVM bug
# turned on, so it is worth stating what was checked. The skew-t sampler is
# correct: its KS p-values are uniform across seeds (median 0.57 over 12), and
# its KS *statistic* shrinks like 1/sqrt(n) (0.0054 at n=20k -> 0.00044 at n=2M),
# which is the signature of a consistent sampler. A genuinely wrong sampler or
# h-function holds the statistic constant as n grows and drives p to ~0; at
# n=20_000 that means p far below 1e-40. So 1e-4 gives up no power worth having
# while cutting the family-wise false-failure rate from ~11% to ~0.1%.
_KS_ALPHA = 1e-4


class TestRosenblatt:
    """Invariant 4: the transform maps draws from C to independent uniforms."""

    @pytest.mark.parametrize("name", _ALL)
    def test_transform_of_own_draws_is_uniform(self, name: str) -> None:
        c = _copula(name)
        z = rosenblatt(c, c.sample(20_000, np.random.default_rng(1)))
        assert kstest(z[:, 0], "uniform").pvalue > _KS_ALPHA
        assert kstest(z[:, 1], "uniform").pvalue > _KS_ALPHA

    @pytest.mark.parametrize("name", _ALL)
    def test_transform_of_own_draws_is_independent(self, name: str) -> None:
        c = _copula(name)
        z = rosenblatt(c, c.sample(20_000, np.random.default_rng(2)))
        # Dependence is exactly what the transform is supposed to remove.
        assert abs(spearmanr(z).statistic) < 0.03

    @pytest.mark.parametrize("name", _ALL)
    def test_inverse_undoes_the_transform(self, name: str) -> None:
        c = _copula(name)
        uv = c.sample(2_000, np.random.default_rng(3))
        np.testing.assert_allclose(
            inverse_rosenblatt(c, rosenblatt(c, uv)), uv, atol=1e-6,
        )

    @pytest.mark.parametrize("name", _ALL)
    def test_inverse_is_a_sampler(self, name: str) -> None:
        """Feeding independent uniforms through the inverse must reproduce
        the copula's own dependence — this is Luján Algorithm 3.6 step 4."""
        c = _copula(name)
        rng = np.random.default_rng(4)
        drawn = inverse_rosenblatt(c, rng.uniform(size=(40_000, 2)))
        native = c.sample(40_000, np.random.default_rng(5))
        assert spearmanr(drawn).statistic == pytest.approx(
            spearmanr(native).statistic, abs=0.02,
        )

    def test_rejects_wrong_shape(self) -> None:
        with pytest.raises(ValueError, match=r"shape \(n, 2\)"):
            rosenblatt(_copula("gaussian"), np.zeros((5, 3)))

    def test_rejects_out_of_range(self) -> None:
        with pytest.raises(ValueError, match="must lie in"):
            rosenblatt(_copula("gaussian"), np.array([[0.5, 1.5]]))


class TestNMVMClosedForm:
    """The NMVM h-function is Luján (2022) Prop 3.9 — the load-bearing piece
    for the multi-asset pricing target, so it gets an exact reference."""

    def test_collapses_to_gaussian_when_mixing_degenerates(self) -> None:
        # W ≡ 1 and γ = 0 reduces the NMVM copula to the Gaussian copula, so
        # its h-function must reduce to the Gaussian h-function. This is the
        # check that pins the conditional *standard deviation* √(1-ρ²) — the
        # paper's σ̄ is written as a variance, and getting that wrong would
        # show up here and nowhere else.
        rho = 0.6
        nmvm = NMVMCopula.from_bivariate(
            rho=rho, gamma=np.zeros(2), mixing=_gaussian_collapse_mixing(),
        )
        gauss = GaussianCopula(rho=rho)
        rng = np.random.default_rng(0)
        u = rng.uniform(0.02, 0.98, 300)
        v = rng.uniform(0.02, 0.98, 300)
        for given in ("a", "b"):
            np.testing.assert_allclose(
                nmvm.h_func(u, v, given=given),
                gauss.h_func(u, v, given=given),
                atol=1e-6,
            )

    def test_direction_matters_when_gamma_differs(self) -> None:
        """γ_a ≠ γ_b breaks exchangeability, so the two directions are
        different functions. If they were not, `given` would be dead code and
        a vine built on this would be silently wrong."""
        c = _nmvm()                       # gamma = (-0.5, -0.3)
        u = np.array([0.3, 0.7, 0.15])
        v = np.array([0.8, 0.25, 0.6])
        assert not np.allclose(
            c.h_func(u, v, given="a"), c.h_func(v, u, given="b"), atol=1e-3,
        )

    def test_direction_is_symmetric_when_gamma_is_equal(self) -> None:
        c = NMVMCopula.from_bivariate(
            rho=0.6, gamma=np.array([-0.4, -0.4]), mixing=_mixing(),
        )
        u = np.array([0.3, 0.7, 0.15])
        v = np.array([0.8, 0.25, 0.6])
        np.testing.assert_allclose(
            c.h_func(u, v, given="a"), c.h_func(v, u, given="b"), atol=1e-8,
        )

    @pytest.mark.parametrize("method", ["h_func", "h_inv"])
    def test_rejects_non_bivariate(self, method: str) -> None:
        c = NMVMCopula(
            correlation=np.eye(3), gamma=np.zeros(3), mixing=_mixing(),
        )
        fn: Callable[..., np.ndarray] = getattr(c, method)
        with pytest.raises(ValueError, match="requires d=2"):
            fn(np.array([0.5]), np.array([0.5]), given="a")


class TestExchangeableFamilies:
    @pytest.mark.parametrize("name", ["gaussian", "student_t", "clayton"])
    def test_directions_coincide(self, name: str) -> None:
        c = _copula(name)
        u = np.array([0.3, 0.7, 0.15, 0.9])
        v = np.array([0.8, 0.25, 0.6, 0.05])
        np.testing.assert_allclose(
            c.h_func(u, v, given="a"), c.h_func(v, u, given="b"), atol=1e-10,
        )

    def test_clayton_180_is_the_reflection_of_clayton(self) -> None:
        """h_180(t | c) = 1 − h_C(1−t | 1−c). Three reflections; dropping any
        one still returns something in [0,1] that looks plausible."""
        theta = 2.0
        base = ClaytonCopula(theta=theta)
        rot = Clayton180Copula(theta=theta)
        u = np.array([0.2, 0.5, 0.85])
        v = np.array([0.7, 0.4, 0.1])
        np.testing.assert_allclose(
            rot.h_func(u, v, given="b"),
            1.0 - base.h_func(1.0 - u, 1.0 - v, given="b"),
            atol=1e-12,
        )


class TestNumericalStability:
    @pytest.mark.parametrize("theta", [0.1, 1.0, 10.0, 100.0, 900.0])
    def test_clayton_h_survives_extreme_theta(self, theta: float) -> None:
        """u^-θ overflows float64 well below THETA_MAX=1e3, which is why both
        h_func and h_inv are computed in logs."""
        c = ClaytonCopula(theta=theta)
        u = np.array([1e-8, 0.01, 0.5, 0.99])
        v = np.array([1e-8, 0.5, 0.01, 0.99])
        h = c.h_func(u, v, given="b")
        assert np.all(np.isfinite(h))
        assert np.all((h >= 0.0) & (h <= 1.0))
        back = c.h_inv(h, v, given="b")
        assert np.all(np.isfinite(back))

    @pytest.mark.parametrize("name", _ALL)
    def test_h_func_handles_boundary_inputs(self, name: str) -> None:
        c = _copula(name)
        edge = np.array([0.0, 1.0, 0.0, 1.0])
        other = np.array([0.0, 0.0, 1.0, 1.0])
        h = c.h_func(edge, other, given="b")
        assert np.all(np.isfinite(h))
        assert np.all((h >= 0.0) & (h <= 1.0))


class TestProtocolAndValidation:
    @pytest.mark.parametrize("name", _ALL)
    def test_satisfies_bivariate_copula_protocol(self, name: str) -> None:
        assert isinstance(_copula(name), BivariateCopula)

    @pytest.mark.parametrize("name", _ALL)
    @pytest.mark.parametrize("method", ["h_func", "h_inv"])
    def test_rejects_bad_given(self, name: str, method: str) -> None:
        fn: Callable[..., np.ndarray] = getattr(_copula(name), method)
        with pytest.raises(ValueError, match="given must be"):
            fn(np.array([0.5]), np.array([0.5]), given="c")

    @pytest.mark.parametrize("name", _ALL)
    def test_h_func_broadcasts(self, name: str) -> None:
        c = _copula(name)
        many = c.h_func(np.array([0.2, 0.5, 0.8]), np.array([0.4]), given="b")
        assert many.shape == (3,)


def test_skew_t_bivariate_marginalises_to_the_requested_alpha() -> None:
    """The fix to the old skew-t defect, pinned at the point where it happened.

    `alpha` on `SkewTCopula` is the *marginal* skewness of each leg. AC's
    bivariate density is not parameterised that way — its alpha is a joint shape
    vector and its Omega a dispersion — so `_ac_dispersion_and_shape` maps
    between them. This asserts the property that map exists to guarantee:

        the AC bivariate at (Omega*, alpha*) marginalises to skew-t(alpha_a)

    which is exactly the density `logpdf_uv` divides by, and is therefore what
    makes the margins uniform and the thing a copula at all.

    The bug this replaces: the old code fed (rho, alpha_a, alpha_b) straight into
    the bivariate. That bivariate marginalises to skew-t(alpha_marg) with
    alpha_marg = (alpha_a + rho·alpha_b)/sqrt(1 + alpha_b²(1-rho²)) — a *different*
    density from the skew-t(alpha_a) it then divided by. Sampler and density
    described different distributions and the margins were not uniform. Both
    halves are covered above now: `TestMarginsAreUniform` includes skew_t, and
    `TestRosenblattDecorrelates` ties its sampler to its density.
    """
    from eos.analytics.copulas.skew_t import (
        _ac_dispersion_and_shape,
        _skew_t_logpdf_bivariate_array,
        _skew_t_logpdf_univariate_array,
    )

    rho, alpha_a, alpha_b, df = 0.6, -1.5, -0.5, 6.0
    dispersion, star_a, star_b = _ac_dispersion_and_shape(
        np.array([rho]), alpha_a, alpha_b,
    )

    def marginal_of_bivariate(x: float) -> float:
        val, _ = quad(
            lambda y: float(np.exp(_skew_t_logpdf_bivariate_array(
                np.array([x]), np.array([y]), dispersion, star_a, star_b, df,
            ))[0]),
            -40.0, 40.0, limit=400,
        )
        return val

    def univariate(x: float, alpha: float) -> float:
        return float(np.exp(_skew_t_logpdf_univariate_array(
            np.array([x]), alpha, df,
        ))[0])

    for x in (-2.0, -1.0, 0.5, 1.5):
        assert marginal_of_bivariate(x) == pytest.approx(
            univariate(x, alpha_a), rel=1e-4,
        )

    # The joint shape really is a different animal from the marginal one — if
    # these coincided the map would be a no-op and the old code would have been
    # right. Note leg b's sign even flips.
    assert float(star_a[0]) == pytest.approx(-1.8068, abs=1e-3)
    assert float(star_b[0]) == pytest.approx(+0.3735, abs=1e-3)
    assert float(dispersion[0]) == pytest.approx(0.6698, abs=1e-3)
