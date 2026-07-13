from dataclasses import FrozenInstanceError

import numpy as np
import pytest
from scipy.stats import kstest

from eos.analytics.copulas._rho_recursion import (
    _inverse_modified_logistic,
    modified_logistic,
)
from eos.analytics.copulas.skew_t import (
    _CACHE_DECIMALS,
    _FD_STEP,
    ALPHA_MAX,
    DF_MIN,
    SkewTCopula,
    SkewTCopulaRecursionFit,
    _compute_quantile_arrays,
    _skew_t_logpdf_uv_array,
    fit_skew_t_copula_recursion,
)
from eos.analytics.copulas.student_t import StudentTCopula


def _simulate_skew_t_recursion_pits(
    *, omega: float, alpha: float, beta: float, rho_initial: float,
    alpha_a: float, alpha_b: float, df: float, n: int, seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    """PITs from the Patton skew-t recursion, driven one step at a time through
    the production `SkewTCopula.sample`.

    Note `_inverse_modified_logistic`, not `arctanh`: the recursion's link is
    modified_logistic(x) = tanh(x/2), so seeding rho_tilde with arctanh(rho)
    would start the chain at the wrong rho and silently mis-specify the DGP
    relative to the model being fitted.
    """
    from scipy.stats import norm

    rng = np.random.default_rng(seed)
    rho_tilde = float(_inverse_modified_logistic(rho_initial))
    u = np.empty(n)
    v = np.empty(n)
    for t in range(n):
        copula = SkewTCopula(
            rho=float(modified_logistic(rho_tilde)),
            alpha_a=alpha_a, alpha_b=alpha_b, df=df,
        )
        draw = copula.sample(1, rng)
        u[t], v[t] = float(draw[0, 0]), float(draw[0, 1])
        psi = float(norm.ppf(u[t]) * norm.ppf(v[t]))
        rho_tilde = omega + beta * rho_tilde + alpha * psi
    return u, v


def test_skew_t_is_frozen_dataclass() -> None:
    c = SkewTCopula(rho=0.5, alpha_a=1.0, alpha_b=0.5, df=5.0)
    with pytest.raises(FrozenInstanceError):
        c.rho = 0.6  # type: ignore[misc]


@pytest.mark.parametrize("rho", [-1.0, -0.999999, 1.0, 1.000001])
def test_skew_t_rejects_rho_out_of_range(rho: float) -> None:
    with pytest.raises(ValueError, match="rho"):
        SkewTCopula(rho=rho, alpha_a=0.0, alpha_b=0.0, df=5.0)


@pytest.mark.parametrize("alpha", [-ALPHA_MAX - 0.1, ALPHA_MAX + 0.1])
def test_skew_t_rejects_alpha_out_of_range(alpha: float) -> None:
    with pytest.raises(ValueError, match="alpha"):
        SkewTCopula(rho=0.0, alpha_a=alpha, alpha_b=0.0, df=5.0)
    with pytest.raises(ValueError, match="alpha"):
        SkewTCopula(rho=0.0, alpha_a=0.0, alpha_b=alpha, df=5.0)


def test_skew_t_rejects_df_below_min() -> None:
    with pytest.raises(ValueError, match="df"):
        SkewTCopula(rho=0.0, alpha_a=0.0, alpha_b=0.0, df=DF_MIN - 0.01)


def test_skew_t_reduces_to_student_t_when_alpha_zero() -> None:
    """When alpha=(0, 0), the AC skew-t copula reduces to Student-t.
    Oracle: the existing StudentTCopula impl (different code path)."""
    c_skew = SkewTCopula(rho=0.5, alpha_a=0.0, alpha_b=0.0, df=5.0)
    c_t = StudentTCopula(rho=0.5, df=5.0)
    for u, v in [(0.3, 0.4), (0.5, 0.5), (0.8, 0.2), (0.9, 0.9)]:
        skew_val = c_skew.logpdf_uv(u, v)
        t_val = c_t.logpdf_uv(u, v)
        assert skew_val == pytest.approx(t_val, abs=1e-4), \
            f"({u}, {v}): skew={skew_val}, t={t_val}"


def test_skew_t_logpdf_normalises_to_one() -> None:
    """Independent oracle (a): integrate exp(logpdf) over a fine grid in
    [0,1]^2 and verify the result is near 1.0. Catches gross errors in
    the density formula."""
    c = SkewTCopula(rho=0.4, alpha_a=1.0, alpha_b=-0.5, df=5.0)
    n = 32
    grid = np.linspace(0.01, 0.99, n)
    du = grid[1] - grid[0]
    integral = 0.0
    for u in grid:
        for v in grid:
            integral += float(np.exp(c.logpdf_uv(float(u), float(v))))
    integral *= du * du
    assert integral == pytest.approx(1.0, abs=0.05)


def test_skew_t_sample_returns_correct_shape() -> None:
    rng = np.random.default_rng(0)
    samples = SkewTCopula(
        rho=0.5, alpha_a=1.0, alpha_b=0.5, df=5.0,
    ).sample(1000, rng)
    assert samples.shape == (1000, 2)
    assert np.all((samples > 0.0) & (samples < 1.0))


def test_skew_t_sample_marginals_are_uniform() -> None:
    rng = np.random.default_rng(1)
    samples = SkewTCopula(
        rho=0.3, alpha_a=1.5, alpha_b=-1.0, df=6.0,
    ).sample(20000, rng)
    for col in (0, 1):
        _stat, p = kstest(samples[:, col], "uniform")
        assert p > 0.01, f"col {col}: KS p={p}"


def test_skew_t_sample_reduces_to_student_t_when_alpha_zero() -> None:
    """Sample mean/var/correlation should match Student-t within MC noise."""
    rng_a = np.random.default_rng(2)
    rng_b = np.random.default_rng(2)
    skew_samples = SkewTCopula(
        rho=0.5, alpha_a=0.0, alpha_b=0.0, df=5.0,
    ).sample(5000, rng_a)
    t_samples = StudentTCopula(rho=0.5, df=5.0).sample(5000, rng_b)
    # Use rank correlation since copulas have uniform marginals.
    skew_rho = float(np.corrcoef(skew_samples[:, 0], skew_samples[:, 1])[0, 1])
    t_rho = float(np.corrcoef(t_samples[:, 0], t_samples[:, 1])[0, 1])
    assert skew_rho == pytest.approx(t_rho, abs=0.05)


class TestSkewTTailDependence:
    """Tail dependence, checked against oracles rather than against itself.

    This used to be Monte Carlo (n=500_000, seed 0) and was tested only at
    alpha=0 — where the implementation *short-circuited to the Student-t closed
    form*, so the general path was never executed by any test. Everything below
    now runs the real code, and the closed-form case is a genuine check on it.
    """

    @pytest.mark.parametrize("rho", [-0.4, 0.3, 0.6, 0.8])
    def test_reduces_to_student_t_when_alpha_zero(self, rho: float) -> None:
        """The one case with a closed form. The quadrature is exact, so this is
        held to 1e-8 rather than the 1e-6 the old Monte Carlo needed."""
        skew = SkewTCopula(rho=rho, alpha_a=0.0, alpha_b=0.0, df=6.0)
        t = StudentTCopula(rho=rho, df=6.0)
        assert skew.lower_tail_dependence() == pytest.approx(
            t.lower_tail_dependence(), abs=1e-8,
        )
        assert skew.upper_tail_dependence() == pytest.approx(
            t.upper_tail_dependence(), abs=1e-8,
        )

    @pytest.mark.parametrize(
        ("rho", "alpha_a", "alpha_b"),
        [(0.6, -1.5, -0.5), (0.3, 2.0, -1.0), (0.7, 3.0, -2.0)],
    )
    def test_reflecting_both_alphas_swaps_the_tails(
        self, rho: float, alpha_a: float, alpha_b: float,
    ) -> None:
        """Negating both skewness parameters mirrors the distribution about the
        origin, so the lower tail becomes the upper one. Free invariant, holds
        exactly, and independent of any closed form — it would catch a sign or
        orthant error in the spectral integral that the alpha=0 case cannot
        (there, both tails are equal by symmetry anyway).
        """
        lower = SkewTCopula(
            rho=rho, alpha_a=alpha_a, alpha_b=alpha_b, df=6.0,
        ).lower_tail_dependence()
        upper = SkewTCopula(
            rho=rho, alpha_a=-alpha_a, alpha_b=-alpha_b, df=6.0,
        ).upper_tail_dependence()
        assert lower == pytest.approx(upper, abs=1e-12)

    @pytest.mark.parametrize(
        ("rho", "alpha_a", "alpha_b"),
        [(0.6, -1.5, -0.5), (0.3, 2.0, -1.0), (0.6, 0.0, 0.0)],
    )
    def test_matches_the_exact_copula_cdf(
        self, rho: float, alpha_a: float, alpha_b: float,
    ) -> None:
        """lambda_L = lim_{q->0} C(q,q)/q, against a C built entirely outside eos.

        The oracle uses the Azzalini-Capitanio identity — a skew-t CDF is
        2*T_{d+1} of an augmented (d+1)-dimensional t — so both the margins and
        the joint come from scipy's `multivariate_t`, with no eos density, no
        spline, and no sampler anywhere in the path. That is what makes this a
        check rather than a restatement.

        C(q,q)/q descends to lambda from above, so the assertion is one-sided
        with a cap: at q=1e-4 the residual gap runs 0.002-0.014 across these
        cases. It is not tightened further because scipy's Genz quadrature loses
        absolute precision once C(q,q) falls below ~1e-7, which rules out
        smaller q. (The same limit is why `test_copulas_tail_dependence.py`'s
        h-function oracle cannot reach skew-t; that one is additionally blocked
        by skew_t's own _PIT_EPS=1e-6 quantile clamp.)
        """
        from scipy.optimize import brentq
        from scipy.stats import multivariate_t

        from eos.analytics.copulas.skew_t import _ac_dispersion_and_shape

        df, q = 6.0, 1e-4

        def marginal_cdf(z: float, alpha: float) -> float:
            d = alpha / np.sqrt(1.0 + alpha ** 2)
            shape = np.array([[1.0, -d], [-d, 1.0]])
            return 2.0 * multivariate_t(
                loc=[0.0, 0.0], shape=shape, df=df,
            ).cdf([0.0, z], maxpts=400_000)

        def marginal_ppf(p: float, alpha: float) -> float:
            return float(brentq(
                lambda z: marginal_cdf(z, alpha) - p, -400.0, 50.0, xtol=1e-13,
            ))

        disp, star_a, star_b = _ac_dispersion_and_shape(
            np.array([rho]), alpha_a, alpha_b,
        )
        omega = float(disp[0])
        cov = np.array([[1.0, omega], [omega, 1.0]])
        shape_vec = np.array([float(star_a[0]), float(star_b[0])])
        delta = cov @ shape_vec / np.sqrt(1.0 + shape_vec @ cov @ shape_vec)
        augmented = np.block([
            [np.array([[1.0]]), -delta[None, :]],
            [-delta[:, None], cov],
        ])
        joint = 2.0 * multivariate_t(
            loc=np.zeros(3), shape=augmented, df=df,
        ).cdf(
            [0.0, marginal_ppf(q, alpha_a), marginal_ppf(q, alpha_b)],
            maxpts=4_000_000,
        )

        exceedance = joint / q
        lam = SkewTCopula(
            rho=rho, alpha_a=alpha_a, alpha_b=alpha_b, df=df,
        ).lower_tail_dependence()
        assert exceedance >= lam - 1e-3, (
            f"lambda={lam:.4f} exceeds the exact copula's own C(q,q)/q "
            f"={exceedance:.4f} at q={q:g}"
        )
        assert exceedance - lam < 0.02

    def test_negative_skew_favours_the_lower_tail(self) -> None:
        c = SkewTCopula(rho=0.6, alpha_a=-2.0, alpha_b=0.0, df=5.0)
        assert c.lower_tail_dependence() > c.upper_tail_dependence()


class TestSkewTFitGradientIsResolvable:
    """The quantile transform is a *step function* of alpha and df.

    Interpolators are cached on (alpha, df) rounded to `_CACHE_DECIMALS`, so
    anything downstream of x = F^-1(u; alpha, df) only moves in steps of 1e-4.
    scipy's default finite-difference step (~1.5e-8) lands inside a flat tread and
    reports *exactly zero* gradient through that channel — which for alpha is the
    dominant one. That is why `fit_skew_t_copula_recursion` sets `eps=_FD_STEP`.

    These two constants are coupled, and nothing else in the codebase makes the
    coupling visible, so it is asserted here. It is not hypothetical: with the
    default step the fit returned alpha_a = +0.12 on data built with alpha_a =
    -1.0 — the wrong sign — at a log-likelihood 7.6 worse than the truth.
    """

    def test_fd_step_exceeds_the_cache_quantisation(self) -> None:
        assert _FD_STEP > 10.0 ** (-_CACHE_DECIMALS)

    def test_a_sub_quantisation_bump_moves_nothing(self) -> None:
        """Documents the trap: the objective really is flat at scipy's default
        step, so a gradient taken there is not merely inaccurate — it is zero."""
        rng = np.random.default_rng(0)
        s = SkewTCopula(rho=0.5, alpha_a=-1.0, alpha_b=-0.4, df=6.0).sample(300, rng)
        u, v = s[:, 0], s[:, 1]
        base, _ = _compute_quantile_arrays(u, v, -1.0, -0.4, 6.0)
        nudged, _ = _compute_quantile_arrays(u, v, -1.0 + 1.5e-8, -0.4, 6.0)
        assert np.array_equal(base, nudged)

    def test_the_fd_step_itself_does_move_it(self) -> None:
        rng = np.random.default_rng(0)
        s = SkewTCopula(rho=0.5, alpha_a=-1.0, alpha_b=-0.4, df=6.0).sample(300, rng)
        u, v = s[:, 0], s[:, 1]
        base, _ = _compute_quantile_arrays(u, v, -1.0, -0.4, 6.0)
        stepped, _ = _compute_quantile_arrays(u, v, -1.0 + _FD_STEP, -0.4, 6.0)
        assert not np.allclose(base, stepped)


def test_skew_t_static_likelihood_peaks_at_the_true_skewness() -> None:
    """alpha IS identified — the copula log-likelihood is maximised at the truth.

    Worth pinning separately from the fit, because it is what proves the *density*
    is right and localises any recovery failure to the optimizer. It also records
    how flat the surface is: at n=40_000 only ~0.2 log-likelihood units separate
    alpha_a = -1.0 from -0.8. That flatness is a real statistical property of the
    skew-t copula, and it is why the recursion fit below can only be asked for the
    sign and rough magnitude of alpha, never a tight tolerance.
    """
    rho, alpha_a, alpha_b, df = 0.5, -1.0, -0.4, 6.0
    n = 20_000
    s = SkewTCopula(
        rho=rho, alpha_a=alpha_a, alpha_b=alpha_b, df=df,
    ).sample(n, np.random.default_rng(0))

    def log_likelihood(candidate: float) -> float:
        return float(_skew_t_logpdf_uv_array(
            s[:, 0], s[:, 1], np.full(n, rho), candidate, alpha_b, df,
        ).sum())

    grid = [-2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0]
    best = max(grid, key=log_likelihood)
    assert best == alpha_a
    # ...and being wrong about the sign is heavily penalised, which is exactly
    # what the pre-fix optimizer did.
    assert log_likelihood(alpha_a) > log_likelihood(-alpha_a) + 100.0


def test_skew_t_fit_recovers_the_sign_and_scale_of_the_skewness() -> None:
    """Regression test for the finite-difference bug.

    Before the `eps=_FD_STEP` fix this returned alpha_a = +0.12 — positive, on
    data generated with alpha_a = -1.0.

    The bounds are deliberately loose and one-sided. Per
    `test_skew_t_static_likelihood_peaks_at_the_true_skewness`, the likelihood is
    very flat in alpha, so at n=2000 the estimate is biased toward zero (mean
    -0.49 over 5 seeds, sd 0.22) and no tight tolerance would be honest. What can
    be demanded is that the fitter get the sign right and find a materially
    non-zero skew — which the broken version could not do.
    """
    u, v = _simulate_skew_t_recursion_pits(
        omega=0.02, alpha=0.05, beta=0.93, rho_initial=0.3,
        alpha_a=-1.0, alpha_b=-0.4, df=6.0, n=2000, seed=0,
    )
    fit = fit_skew_t_copula_recursion(u, v)
    assert fit.alpha_a < -0.3
    assert fit.alpha_b < -0.2
    assert DF_MIN < fit.df < 12.0


def test_skew_t_fit_returns_recursion_fit() -> None:
    # Use a relatively short series for speed; the fit takes time.
    rng = np.random.default_rng(0)
    c = SkewTCopula(rho=0.5, alpha_a=1.0, alpha_b=-0.5, df=6.0)
    samples = c.sample(1000, rng)
    fit = fit_skew_t_copula_recursion(samples[:, 0], samples[:, 1])
    assert isinstance(fit, SkewTCopulaRecursionFit)
    assert fit.n_obs == 1000
    assert fit.rho_trajectory.shape == (1001,)
    assert DF_MIN <= fit.df <= 100.0


def test_logpdf_univariate_array_matches_scalar() -> None:
    """Vectorised _skew_t_logpdf_univariate_array agrees pointwise with
    the scalar _skew_t_logpdf_univariate."""
    from eos.analytics.copulas.skew_t import (
        _skew_t_logpdf_univariate,
        _skew_t_logpdf_univariate_array,
    )
    rng = np.random.default_rng(0)
    z = rng.uniform(-3.0, 3.0, size=200)
    alpha = 1.5
    df = 5.0
    actual = _skew_t_logpdf_univariate_array(z, alpha, df)
    expected = np.array([_skew_t_logpdf_univariate(float(zi), alpha, df) for zi in z])
    np.testing.assert_allclose(actual, expected, rtol=1e-10)


def test_logpdf_bivariate_array_matches_scipy_for_zero_alpha() -> None:
    """When alpha = 0, the vectorised AC bivariate logpdf reduces to
    scipy.stats.multivariate_t.logpdf (different code path → independent
    oracle)."""
    from scipy.stats import multivariate_t

    from eos.analytics.copulas.skew_t import _skew_t_logpdf_bivariate_array
    rng = np.random.default_rng(1)
    x = rng.standard_normal(50)
    y = rng.standard_normal(50)
    rho_vec = rng.uniform(-0.5, 0.5, size=50)
    df = 6.0
    actual = _skew_t_logpdf_bivariate_array(x, y, rho_vec, 0.0, 0.0, df)
    expected = np.array([
        multivariate_t.logpdf(
            np.array([xi, yi]), loc=[0.0, 0.0],
            shape=np.array([[1.0, r], [r, 1.0]]), df=df,
        )
        for xi, yi, r in zip(x, y, rho_vec, strict=True)
    ])
    np.testing.assert_allclose(actual, expected, rtol=1e-10)


def test_logpdf_bivariate_array_matches_scalar_for_nonzero_alpha() -> None:
    """For nonzero alpha, _skew_t_logpdf_bivariate_array agrees pointwise
    with the scalar _skew_t_logpdf_bivariate."""
    from eos.analytics.copulas.skew_t import (
        _skew_t_logpdf_bivariate,
        _skew_t_logpdf_bivariate_array,
    )
    rng = np.random.default_rng(2)
    x = rng.standard_normal(50)
    y = rng.standard_normal(50)
    rho_vec = rng.uniform(-0.5, 0.5, size=50)
    alpha_a, alpha_b, df = 1.0, -0.5, 5.0
    actual = _skew_t_logpdf_bivariate_array(x, y, rho_vec, alpha_a, alpha_b, df)
    expected = np.array([
        _skew_t_logpdf_bivariate(float(xi), float(yi), float(r),
                                  alpha_a, alpha_b, df)
        for xi, yi, r in zip(x, y, rho_vec, strict=True)
    ])
    np.testing.assert_allclose(actual, expected, rtol=1e-10)


def test_logpdf_bivariate_array_validates_shape() -> None:
    from eos.analytics.copulas.skew_t import _skew_t_logpdf_bivariate_array
    with pytest.raises(ValueError, match="share shape"):
        _skew_t_logpdf_bivariate_array(
            np.array([0.0, 1.0]), np.array([0.0]), np.array([0.0]),
            0.0, 0.0, 5.0,
        )


def test_logpdf_uv_array_matches_scalar_skew_t_copula_logpdf() -> None:
    """Vectorised _skew_t_logpdf_uv_array agrees pointwise with
    SkewTCopula(rho_i).logpdf_uv at each point. Independent oracle:
    the scalar code path takes a different route (constructs a copula
    per point + length-1 array call) so this catches refactor regressions."""
    from eos.analytics.copulas.skew_t import _skew_t_logpdf_uv_array
    rng = np.random.default_rng(3)
    u = rng.uniform(0.05, 0.95, size=200)
    v = rng.uniform(0.05, 0.95, size=200)
    rho = rng.uniform(-0.7, 0.7, size=200)
    alpha_a, alpha_b, df = 1.0, -0.5, 5.0
    actual = _skew_t_logpdf_uv_array(u, v, rho, alpha_a, alpha_b, df)
    expected = np.array([
        SkewTCopula(
            rho=float(r), alpha_a=alpha_a, alpha_b=alpha_b, df=df,
        ).logpdf_uv(float(ui), float(vi))
        for ui, vi, r in zip(u, v, rho, strict=True)
    ])
    np.testing.assert_allclose(actual, expected, rtol=1e-10)


def test_skew_t_fit_speedup_at_n_10000() -> None:
    """Perf gate: at n=10000, fit_skew_t_copula_recursion completes in
    < 10 seconds. Before vectorisation the same size took >5 minutes."""
    import time

    rng = np.random.default_rng(4)
    c = SkewTCopula(rho=0.5, alpha_a=1.0, alpha_b=-0.5, df=6.0)
    samples = c.sample(10_000, rng)
    t0 = time.perf_counter()
    fit = fit_skew_t_copula_recursion(samples[:, 0], samples[:, 1])
    elapsed = time.perf_counter() - t0
    assert fit.n_obs == 10_000
    assert elapsed < 10.0, (
        f"skew-t fit at n=10000 took {elapsed:.1f}s; budget 10s"
    )
