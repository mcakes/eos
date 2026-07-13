"""Tail dependence, checked against something other than itself.

Every other λ test in this repo restates the implementation's own formula.
`test_copulas_clayton.py:91` asserts `λ == 2**(-1/θ)` against code that computes
`2**(-1/θ)`; `test_copulas_upper_tail_dependence.py:22` re-derives the Student-t
formula with `cdf(-x)` instead of `sf(x)` — the same expression, spelled
differently. A test like that cannot fail for the reason we care about.

The oracle here is independent of the λ formulae, and it is not Monte Carlo.
λ is a limit of the copula *function*:

    λ_L = lim_{q→0}  C(q, q) / q
    λ_U = lim_{q→0}  P(U > 1-q, V > 1-q) / q

and both are recoverable from the h-function by quadrature, since
h(u | s) = P(U ≤ u | V = s):

    C(q, q)              = ∫₀^q      h(q | s)       ds
    P(U > 1-q, V > 1-q)  = ∫_{1-q}^1 [1 - h(1-q|s)] ds

`h_func` is already pinned to each family's density by the ∫-of-logpdf battery in
`test_copulas_h_functions.py`, so this reaches λ *through the density* and never
touches `lower_tail_dependence()`'s own arithmetic. It is deterministic — no
seed, no sampling error — and it converges fast:

    family        claimed_L |  C(q,q)/q @1e-4    @1e-5     @1e-6     @1e-7
    clayton          0.7071 |     0.7071      0.7071    0.7071    0.7071
    student_t        0.2666 |     0.2745      0.2697    0.2678    0.2671
    gaussian         0.0000 |     0.0491      0.0258    0.0137    0.0073
    clayton_180      0.0000 |     0.0003      0.0000    0.0000    0.0000

Note the upper-tail integral is written as ∫[1 - h] rather than the textbook
1 - 2u + C(u,u): the latter subtracts two numbers that both approach 1, and
loses the entire signal to cancellation below q ≈ 1e-5.

Precision is the point. A brute-force Monte Carlo estimate of λ cannot resolve a
`df` vs `df+1` slip in the Student-t formula (0.2666 vs 0.2752) — the residual
bias of the exceedance estimator at any affordable q swamps it. This quadrature
lands within 0.0012 at q=1e-6, which does.

Families whose λ is 0 approach it too slowly for a tight two-sided bound (the
Gaussian is still at 0.0137 by q=1e-6), so they are pinned by their decay law
instead: the ratio must keep collapsing as q shrinks, where a tail-dependent
family plateaus. That is exactly how `NMVMCopula` was caught — its curve decays
at the Gaussian's rate while claiming λ_L = 0.345.
"""
from __future__ import annotations

from itertools import pairwise

import numpy as np
import pytest
from scipy.integrate import quad

from eos.analytics.copulas.base import BivariateCopula
from eos.analytics.copulas.clayton import ClaytonCopula
from eos.analytics.copulas.clayton_180 import Clayton180Copula
from eos.analytics.copulas.gaussian import GaussianCopula
from eos.analytics.copulas.nmvm import MVMixingDistribution, NMVMCopula
from eos.analytics.copulas.skew_t import SkewTCopula
from eos.analytics.copulas.student_t import StudentTCopula


def _mixing() -> MVMixingDistribution:
    return MVMixingDistribution(
        w_values=np.array([0.3, 1.0, 3.0]),
        pi_values=np.array([0.2, 0.7, 0.1]),
    )


def _copula(name: str) -> BivariateCopula:
    return {
        "gaussian": GaussianCopula(rho=0.6),
        "student_t": StudentTCopula(rho=0.6, df=5.0),
        "clayton": ClaytonCopula(theta=2.0),
        "clayton_180": Clayton180Copula(theta=2.0),
        "nmvm": NMVMCopula.from_bivariate(
            rho=0.6, gamma=np.array([-0.5, -0.3]), mixing=_mixing(),
        ),
        "skew_t": SkewTCopula(rho=0.6, alpha_a=-1.5, alpha_b=-0.5, df=6.0),
    }[name]


# skew-t joined in 2026-07. It was unreachable by this oracle twice over, and
# both were real defects rather than reasons to exempt it: its own _PIT_EPS
# clamp (then 1e-6) truncated the quantile transform, so the integrand died
# below q~1e-4; and `h_func_quadrature` integrated [0, t] even for t near 1, so
# the survival quantity 1 - h that the upper corner needs was pure rounding
# error. With the clamp at 1e-10 on an asinh grid, and the quadrature taking the
# complementary integral above t = 1/2, skew-t now converges in both corners
# like every other family.
_ALL = [
    "gaussian", "student_t", "clayton", "clayton_180", "nmvm", "skew_t",
]

# Which families have genuine tail dependence, per corner. Clayton is the lower-
# tail specialist and Clayton-180 its reflection, so they swap. skew-t has both,
# asymmetrically (alpha < 0 on both legs tilts mass into the lower corner). NMVM
# has neither, because a finite mixture of Gaussians inherits Gaussian tails.
_LOWER_DEPENDENT = ["student_t", "clayton", "skew_t"]
_LOWER_INDEPENDENT = ["gaussian", "clayton_180", "nmvm"]
_UPPER_DEPENDENT = ["student_t", "clayton_180", "skew_t"]
_UPPER_INDEPENDENT = ["gaussian", "clayton", "nmvm"]

_Q_LIMIT = 1e-6
# The quadrature lands within ~0.0012 of the true λ at _Q_LIMIT (Student-t;
# Clayton and Clayton-180 are exact). 0.005 leaves room for that while still
# resolving a df-vs-df+1 slip, which moves λ by 0.0086.
_TOL = 0.005
_DECAY_QS = (1e-4, 1e-5, 1e-6)


def _h(c: BivariateCopula, u: float, s: float) -> float:
    """h(u | s) = P(U ≤ u | V = s)."""
    return float(c.h_func(np.array([u]), np.array([s]), given="b")[0])


def _lambda_lower(c: BivariateCopula, q: float) -> float:
    """C(q, q) / q → λ_L as q → 0."""
    joint, _ = quad(lambda s: _h(c, q, s), 0.0, q, limit=200)
    return joint / q


def _lambda_upper(c: BivariateCopula, q: float) -> float:
    """P(U > 1-q, V > 1-q) / q → λ_U as q → 0.

    Written as ∫[1 - h] to avoid the catastrophic cancellation in the
    equivalent 1 - 2u + C(u, u).
    """
    u = 1.0 - q
    joint, _ = quad(lambda s: 1.0 - _h(c, u, s), u, 1.0, limit=200)
    return joint / q


_CORNERS = [
    pytest.param(_lambda_lower, "lower_tail_dependence", id="lower"),
    pytest.param(_lambda_upper, "upper_tail_dependence", id="upper"),
]


class TestClaimedLambdaIsBackedByTheDensity:
    """The universal net: no family may claim more tail mass than its own
    density delivers in the limit.

    One-sided, so it needs no case split and no closed form — it holds whether λ
    is positive or zero, in either corner. This is the check that was missing,
    and it is what catches `NMVMCopula`, which reports a Monte Carlo exceedance
    evaluated at a hardcoded q=0.01 as though it were the limit.
    """

    @pytest.mark.parametrize("name", _ALL)
    @pytest.mark.parametrize(("oracle", "method"), _CORNERS)
    def test_claim_is_not_above_the_limit(
        self, name: str, oracle: object, method: str,
    ) -> None:
        c = _copula(name)
        claimed = float(getattr(c, method)())
        observed = oracle(c, _Q_LIMIT)  # type: ignore[operator]
        assert observed >= claimed - _TOL, (
            f"{name}.{method}() claims {claimed:.4f}, but its own density gives "
            f"{observed:.4f} at q={_Q_LIMIT:g} and still falling. The claimed λ "
            f"is not a limit of this copula."
        )


class TestClosedFormLambdaIsExact:
    """Two-sided and tight, wherever λ is genuinely positive.

    This is the independent oracle the closed forms never had. It is sharp enough
    to catch a `df` vs `df+1` slip in the Student-t formula (which moves λ by
    0.0086) — something no affordable Monte Carlo estimate can resolve.
    """

    @pytest.mark.parametrize("name", _LOWER_DEPENDENT)
    def test_lower(self, name: str) -> None:
        c = _copula(name)
        assert _lambda_lower(c, _Q_LIMIT) == pytest.approx(
            float(c.lower_tail_dependence()), abs=_TOL,
        )

    @pytest.mark.parametrize("name", _UPPER_DEPENDENT)
    def test_upper(self, name: str) -> None:
        c = _copula(name)
        assert _lambda_upper(c, _Q_LIMIT) == pytest.approx(
            float(c.upper_tail_dependence()), abs=_TOL,
        )


class TestZeroLambdaFamiliesActuallyDecayToZero:
    """Where λ = 0 the limit is approached too slowly to bound directly, so pin
    the decay instead: the ratio must keep collapsing as q shrinks. A genuinely
    tail-dependent copula plateaus — Clayton is flat to 4dp across four decades
    of q — while one without tail dependence keeps halving.
    """

    @pytest.mark.parametrize("name", _LOWER_INDEPENDENT)
    def test_lower_reports_zero(self, name: str) -> None:
        assert _copula(name).lower_tail_dependence() == 0.0

    @pytest.mark.parametrize("name", _UPPER_INDEPENDENT)
    def test_upper_reports_zero(self, name: str) -> None:
        assert _copula(name).upper_tail_dependence() == 0.0

    @pytest.mark.parametrize("name", _LOWER_INDEPENDENT)
    def test_lower_curve_collapses(self, name: str) -> None:
        curve = [_lambda_lower(_copula(name), q) for q in _DECAY_QS]
        for coarse, fine in pairwise(curve):
            assert fine < 0.67 * coarse, (
                f"{name} claims λ_L=0 but C(q,q)/q is not collapsing: {curve}"
            )
        assert curve[-1] < 0.05

    @pytest.mark.parametrize("name", _UPPER_INDEPENDENT)
    def test_upper_curve_collapses(self, name: str) -> None:
        curve = [_lambda_upper(_copula(name), q) for q in _DECAY_QS]
        for coarse, fine in pairwise(curve):
            assert fine < 0.67 * coarse, (
                f"{name} claims λ_U=0 but the survival ratio is not "
                f"collapsing: {curve}"
            )
        assert curve[-1] < 0.05


class TestDiscreteMixingNMVMHasNoTailDependence:
    """The theorem behind the NMVM finding, pinned so it cannot regress.

    Conditional on W=w an NMVM vector is Gaussian, and a *finite* mixture of
    Gaussians inherits Gaussian tail behaviour — so λ = 0 in both corners.
    Extracting λ > 0 from a mean-variance mixture needs a mixing variable with a
    regularly-varying tail (inverse-gamma, which is what yields the Student-t);
    a 2-4 point W cannot supply one.

    So NMVM's λ is derivable, not estimable, and its tail must decay at the
    Gaussian's rate. It does — the two curves halve per decade of q in lockstep.
    """

    def test_tail_decays_at_the_gaussian_rate(self) -> None:
        def _decay(c: BivariateCopula) -> list[float]:
            curve = [_lambda_lower(c, q) for q in _DECAY_QS]
            return [fine / coarse for coarse, fine in pairwise(curve)]

        # Same decay law => same tail class => same λ, namely zero.
        np.testing.assert_allclose(
            _decay(_copula("nmvm")), _decay(_copula("gaussian")), atol=0.05,
        )

    def test_still_fattens_the_joint_corner_at_tradeable_thresholds(self) -> None:
        """The finite-q exceedance is *real signal* — it is what the model is for,
        and what the old λ number was reaching for. NMVM puts substantially more
        mass in the joint lower corner than a Gaussian of the same ρ. Only the
        asymptotic λ is zero; conflating the two is the bug."""
        nmvm = _lambda_lower(_copula("nmvm"), 0.01)
        gaussian = _lambda_lower(_copula("gaussian"), 0.01)
        assert nmvm > 1.5 * gaussian
