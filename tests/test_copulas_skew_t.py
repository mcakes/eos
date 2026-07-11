from dataclasses import FrozenInstanceError

import numpy as np
import pytest
from scipy.stats import kstest

from eos.analytics.copulas.skew_t import (
    ALPHA_MAX,
    DF_MIN,
    SkewTCopula,
    SkewTCopulaRecursionFit,
    fit_skew_t_copula_recursion,
)
from eos.analytics.copulas.student_t import StudentTCopula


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


def test_skew_t_tail_dependence_reduces_to_student_t_when_alpha_zero() -> None:
    c_skew = SkewTCopula(rho=0.5, alpha_a=0.0, alpha_b=0.0, df=5.0)
    c_t = StudentTCopula(rho=0.5, df=5.0)
    assert c_skew.lower_tail_dependence() == pytest.approx(
        c_t.lower_tail_dependence(), abs=1e-6,
    )
    assert c_skew.upper_tail_dependence() == pytest.approx(
        c_t.upper_tail_dependence(), abs=1e-6,
    )


def test_skew_t_tail_dependence_asymmetric_for_asymmetric_alpha() -> None:
    """With alpha_a < 0 (negative skew on leg a), lower TD should
    exceed upper TD."""
    c = SkewTCopula(rho=0.6, alpha_a=-2.0, alpha_b=0.0, df=5.0)
    assert c.lower_tail_dependence() > c.upper_tail_dependence()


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
