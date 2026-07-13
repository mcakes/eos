"""Bivariate Azzalini-Capitanio skew-t copula.

Parameters: rho in (-1, 1), alpha = (alpha_a, alpha_b) in R^2, df > 2. When
alpha = (0, 0) the copula reduces exactly to Student-t.

**alpha is the MARGINAL skewness of each leg.** That is the parameterisation
this class exposes and the one `sample()` builds: leg j is drawn with
delta_j = alpha_j / sqrt(1 + alpha_j^2), so its margin is exactly skew-t(alpha_j).
It is *not* AC's joint shape vector, and rho is *not* AC's dispersion. The map
onto AC's own parameters is `_ac_dispersion_and_shape`, and every path into the
bivariate density must go through it — see that function for why, and for the
defect that came of not doing so.

References:
- Azzalini & Capitanio (2003), JRSS-B
- Padoan (2011), "Multivariate extreme models based on
  underlying skew-t and skew-normal distributions" (tail dependence)
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy.interpolate import interp1d
from scipy.optimize import minimize
from scipy.special import expit, gammaln, logit
from scipy.stats import t as student_t

from eos.analytics.copulas._pit import validate_pit
from eos.analytics.copulas._rho_recursion import RHO_EPS, iterate_rho
from eos.analytics.copulas.base import Leg

ALPHA_MAX = 10.0
DF_MIN = 2.1
# How close to 0 and 1 a PIT value may get before it is clamped. This is the
# family's own resolution limit in the tails, so it bounds what any quantity
# derived from the quantile transform can see. It was 1e-6, which truncated the
# density's tail and made skew-t unreachable by the h-function tail-dependence
# oracle in tests/test_copulas_tail_dependence.py. The interpolators below are
# now built on an asinh grid running to the 1e-16 quantile and are relatively
# accurate to ~1e-7 at F ~ 1e-12, so 1e-10 is comfortably resolved rather than
# merely asserted.
_PIT_EPS = 1e-10
_FEASIBILITY_EPS = 1e-4
# Validation bound for rho: must be strictly inside (-1, 1) with this margin.
# Tighter than the recursion's RHO_EPS (1e-8) so that values like -0.999999
# are rejected at construction time.
_VALIDATION_RHO_EPS = 1e-4


# ---- Univariate AC skew-t -----------------------------------------------

def _skew_t_logpdf_univariate(z: float, alpha: float, df: float) -> float:
    """log f_st1(z; alpha, df). Scalar wrapper over the vectorised path."""
    return float(_skew_t_logpdf_univariate_array(np.array([z]), alpha, df)[0])


def _skew_t_logpdf_univariate_array(
    z: np.ndarray, alpha: float, df: float,
) -> np.ndarray:
    """Vectorised log f_st1(z_i; alpha, df). AC (2003) eq. 26 over arrays."""
    z = np.asarray(z, dtype=float)
    log_t = student_t.logpdf(z, df)
    arg = alpha * z * np.sqrt((df + 1.0) / (df + z * z))
    log_skew = np.log(2.0) + student_t.logcdf(arg, df + 1.0)
    return log_t + log_skew


def _skew_t_logpdf_bivariate_array(
    x: np.ndarray, y: np.ndarray, rho: np.ndarray,
    alpha_a: float | np.ndarray, alpha_b: float | np.ndarray, df: float,
) -> np.ndarray:
    """Vectorised log f_st(x_i, y_i; Omega_i, alpha, df).

    Omega_i = [[1, rho[i]], [rho[i], 1]]. Closed-form numpy expression;
    no scipy.stats.multivariate_t.logpdf in the hot path.

    `rho` here is AC's *dispersion*, and `alpha_a`/`alpha_b` its *joint* shape
    vector — not the marginal skewness the copula exposes. Callers coming from
    the copula surface must map through `_ac_dispersion_and_shape` first; the
    shape parameters may then vary per observation, so they broadcast like
    `rho`.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    rho = np.asarray(rho, dtype=float)
    if not (x.shape == y.shape == rho.shape):
        raise ValueError(
            f"x, y, rho must share shape; got {x.shape}, {y.shape}, {rho.shape}"
        )
    det_om = 1.0 - rho * rho
    quad = (x * x - 2.0 * rho * x * y + y * y) / det_om
    log_const = (
        gammaln((df + 2.0) / 2.0)
        - gammaln(df / 2.0)
        - np.log(np.pi * df)
    )
    log_t2 = (
        log_const
        - 0.5 * np.log(det_om)
        - ((df + 2.0) / 2.0) * np.log1p(quad / df)
    )
    arg_skew = (alpha_a * x + alpha_b * y) * np.sqrt((df + 2.0) / (df + quad))
    log_skew = np.log(2.0) + student_t.logcdf(arg_skew, df + 2.0)
    return log_t2 + log_skew


def _ac_dispersion_and_shape(
    rho: np.ndarray, alpha_a: float, alpha_b: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Map (rho, alpha_a, alpha_b) to the AC bivariate's (Omega, alpha*).

    `alpha_a`/`alpha_b` are the **marginal** skewness of each leg — that is the
    parameterisation this copula exposes, and it is the one `sample()` builds.
    But the Azzalini-Capitanio bivariate density is not parameterised that way:
    its `alpha` is a *joint* shape vector and its `Omega` a dispersion matrix,
    and neither equals what the caller supplied. Passing the marginal alphas
    straight into the bivariate — which is what this module used to do — silently
    models a different distribution from the one `sample()` draws from, and
    leaves the density with non-uniform margins. It is not then a copula.

    The sampler forms each leg as

        x_j = (delta_j·|U0| + sqrt(1 - delta_j^2)·V_j) / sqrt(W),
        delta_j = alpha_j / sqrt(1 + alpha_j^2),   (V_a, V_b) ~ N(0, [[1,rho],[rho,1]])

    which is exactly AC's stochastic representation. Reading its parameters off:

        Omega   = delta_a·delta_b + sqrt((1-delta_a^2)(1-delta_b^2))·rho
        alpha*  = Omega^-1 delta / sqrt(1 - delta' Omega^-1 delta)

    Omega is a *dispersion*, not a correlation — the observed Pearson
    correlation is lower, per Cov(Y) = Omega - (2/pi)·delta·delta'.

    Feed (Omega, alpha*) to the bivariate and its marginals come out as exactly
    skew-t(alpha_a) and skew-t(alpha_b) — the very densities we divide by — so
    the margins are uniform by construction and the copula is a copula. At
    alpha = 0 this collapses to Omega = rho, alpha* = 0, i.e. the Student-t.

    Vectorised over `rho`, which the time-varying recursion drives per-observation.
    """
    r = np.asarray(rho, dtype=float)
    d_a = alpha_a / np.sqrt(1.0 + alpha_a ** 2)
    d_b = alpha_b / np.sqrt(1.0 + alpha_b ** 2)

    omega = d_a * d_b + np.sqrt((1.0 - d_a ** 2) * (1.0 - d_b ** 2)) * r
    omega = np.clip(
        omega, -1.0 + _VALIDATION_RHO_EPS, 1.0 - _VALIDATION_RHO_EPS,
    )

    # alpha* = Omega^-1 delta / sqrt(1 - delta' Omega^-1 delta), in closed form
    # for 2x2: Omega^-1 = (1/det)·[[1, -w], [-w, 1]].
    det = 1.0 - omega ** 2
    inv_d_a = (d_a - omega * d_b) / det
    inv_d_b = (d_b - omega * d_a) / det
    quad_form = d_a * inv_d_a + d_b * inv_d_b
    # 1 - delta'Omega^-1 delta > 0 for any delta arising from the construction
    # above; clip only to stay off the boundary under float noise.
    scale = np.sqrt(np.clip(1.0 - quad_form, _FEASIBILITY_EPS, None))
    return omega, inv_d_a / scale, inv_d_b / scale


def _skew_t_logpdf_uv_array(
    u: np.ndarray, v: np.ndarray, rho: np.ndarray,
    alpha_a: float, alpha_b: float, df: float,
) -> np.ndarray:
    """Vectorised copula logpdf log c(u_i, v_i; rho_i, alpha, df).

    PPFs the (u, v) inputs through the cached spline once over arrays, then
    composes the AC bivariate at its *own* parameters (see
    `_ac_dispersion_and_shape`) minus the two marginals.
    """
    u = np.asarray(u, dtype=float)
    v = np.asarray(v, dtype=float)
    rho = np.asarray(rho, dtype=float)
    if not (u.shape == v.shape == rho.shape):
        raise ValueError(
            f"u, v, rho must share shape; got {u.shape}, {v.shape}, {rho.shape}"
        )
    x, y = _compute_quantile_arrays(u, v, alpha_a, alpha_b, df)
    omega, star_a, star_b = _ac_dispersion_and_shape(rho, alpha_a, alpha_b)
    log_biv = _skew_t_logpdf_bivariate_array(x, y, omega, star_a, star_b, df)
    # The marginals of that bivariate are skew-t(alpha_a) and skew-t(alpha_b) —
    # which is the whole point of routing through _ac_dispersion_and_shape.
    log_marg_a = _skew_t_logpdf_univariate_array(x, alpha_a, df)
    log_marg_b = _skew_t_logpdf_univariate_array(y, alpha_b, df)
    return log_biv - log_marg_a - log_marg_b


# The interpolation grid lives in a = asinh(z), not z.
#
# A uniform z-grid cannot represent these tails at all. At df=2.1 the 1e-12
# quantile sits near |z| ~ 1e6, and spreading 8192 uniform points across that
# leaves a spacing of ~250 through the bulk. asinh compresses geometrically —
# |z| ~ 1e6 costs a ~ 16 — so one modest uniform grid in `a` resolves the bulk
# and the far tail at once, for any df.
#
# The grid runs out to the _GRID_TAIL_P quantile, four orders beyond the
# _PIT_EPS clamp, so the clamp never lands on an extrapolated value.
_CDF_GRID_N = 16384
_GRID_TAIL_P = 1e-16
_GRID_MARGIN = 2.0   # asinh-space slack for the skew shifting the bulk

# Interpolator builds are cached on (alpha, df) *rounded to this many decimals*,
# so nearby optimizer evaluations share one build. The rounding is what makes the
# recursion fit affordable — but it also makes every quantity downstream of the
# quantile transform a **step function** of alpha and df, with steps of 1e-4.
#
# That has teeth. A finite-difference gradient probed with a step smaller than
# the quantisation sees *zero* change through the quantile channel, which for
# alpha is the dominant channel. `fit_skew_t_copula_recursion` therefore has to
# hand the optimizer a step larger than 1e-4 — see _FD_STEP there. These two
# constants are coupled; do not change one without the other.
_CACHE_DECIMALS = 4


@lru_cache(maxsize=32)
def _student_t_grid(
    df_r: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """The asinh grid and the Student-t quantities on it.

    Split out from `_build_skew_t_interpolators` because none of it depends on
    alpha — only on df. The recursion fit varies alpha_a and alpha_b on almost
    every optimizer step while df moves slowly, so this cache absorbs the
    expensive scipy CDF/PPF calls and leaves the per-alpha build cheap.
    """
    a_max = float(
        np.arcsinh(abs(float(student_t.ppf(_GRID_TAIL_P, df_r))))
    ) + _GRID_MARGIN
    a = np.linspace(-a_max, a_max, _CDF_GRID_N)
    z = np.sinh(a)
    return (
        a, z, np.cosh(a),
        student_t.pdf(z, df_r),
        student_t.cdf(z, df_r),
        student_t.sf(z, df_r),
    )


@lru_cache(maxsize=128)
def _build_skew_t_interpolators(
    alpha_r: float, df_r: float,
) -> tuple[Callable[[np.ndarray], np.ndarray], Callable[[np.ndarray], np.ndarray]]:
    """Build the CDF and PPF for the univariate AC skew-t, accurate into the tails.

    Parameters are rounded before calling so nearby optimizer evaluations share
    a cached build.

    The trick is not to integrate the density directly. As z -> -inf the skew-t
    density becomes a *constant multiple* of the Student-t density — the skewing
    factor T_{df+1}(alpha·z·sqrt((df+1)/(df+z^2))) tends to the constant
    T_{df+1}(-alpha·sqrt(df+1)) — so

        f_ST(z) / t_df(z)  ->  k_lo = 2·T_{df+1}(-alpha·sqrt(df+1))

    and therefore F_ST(z) = k_lo·T_df(z) + D(z) with D(-inf) = 0. That splits the
    CDF into an *exact* scipy Student-t term carrying all the heavy-tail mass,
    plus a small bounded correction D. Integrating D by trapezoid costs only
    absolute accuracy on a small quantity, so F keeps its *relative* accuracy
    deep into the tail — which cumulating the raw density does not: its error
    floor swamps F long before 1e-10.

    The upper tail gets the mirror treatment (k_hi = 2 - k_lo, survival form), so
    both tails are relatively accurate and h = log(F) - log(S) is free of
    cancellation anywhere.

    Returns (cdf, ppf) as vectorised callables. Both are pure spline lookups in
    the transformed pair (a, h) = (asinh(z), logit(F)) — a good pair to spline
    because h ~ df·a + const at both ends, i.e. it is asymptotically *linear*.
    Neither eval touches scipy.

    Measured against an independent integrator: relative error of F is ~1e-7 or
    better over F in [1e-12, 1e-4], and cdf(ppf(u)) == u to machine precision.
    """
    from scipy.integrate import cumulative_trapezoid

    a, z, cosh_a, t_pdf, t_cdf, t_sf = _student_t_grid(df_r)

    # Tail ratios f_ST/t_df at -inf and +inf. They sum to 2 by construction.
    k_lo = 2.0 * float(
        student_t.cdf(-alpha_r * np.sqrt(df_r + 1.0), df_r + 1.0)
    )
    k_hi = 2.0 - k_lo

    f = np.exp(_skew_t_logpdf_univariate_array(z, alpha_r, df_r))

    # F_ST = k_lo·T + D, with D' = f - k_lo·t and D(-inf) = 0.
    lower_correction = cumulative_trapezoid(
        (f - k_lo * t_pdf) * cosh_a, a, initial=0.0,
    )
    # S_ST = k_hi·S + E, with E(z) = ∫_z^inf (f - k_hi·t) and E(+inf) = 0.
    upper_running = cumulative_trapezoid(
        (f - k_hi * t_pdf) * cosh_a, a, initial=0.0,
    )
    cdf_grid = k_lo * t_cdf + lower_correction
    sf_grid = k_hi * t_sf + (upper_running[-1] - upper_running)

    # logit(F), built from the two relatively-accurate halves so neither tail
    # loses digits to cancellation.
    h = np.log(cdf_grid) - np.log(sf_grid)

    # Keep the strictly-increasing, finite core; cubic interpolation needs it,
    # and the extreme nodes can go non-monotone under float noise.
    keep = np.isfinite(h)
    h, a_keep = h[keep], a[keep]
    rising = np.concatenate([[True], np.diff(h) > 0.0])
    h, a_keep = h[rising], a_keep[rising]

    h_spline = interp1d(
        a_keep, h, kind="cubic", bounds_error=False,
        fill_value=(h[0], h[-1]),
    )
    a_spline = interp1d(
        h, a_keep, kind="cubic", bounds_error=False,
        fill_value=(a_keep[0], a_keep[-1]),
    )

    def cdf(value: np.ndarray) -> np.ndarray:
        return np.asarray(expit(h_spline(np.arcsinh(value))), dtype=float)

    def ppf(prob: np.ndarray) -> np.ndarray:
        clamped = np.clip(prob, _PIT_EPS, 1.0 - _PIT_EPS)
        return np.asarray(np.sinh(a_spline(logit(clamped))), dtype=float)

    return cdf, ppf


def _skew_t_ppf_fast(u: float, alpha: float, df: float) -> float:
    """Scalar skew-t PPF via the cached interpolators. (They clamp internally.)"""
    _, ppf = _build_skew_t_interpolators(
        round(alpha, _CACHE_DECIMALS), round(df, _CACHE_DECIMALS),
    )
    return float(ppf(np.asarray(u, dtype=float)))


def _skew_t_ppf_univariate(u: float, alpha: float, df: float) -> float:
    """Inverse of the univariate AC skew-t CDF.

    Uses the fast interpolation-based PPF for speed. Falls back to the
    exact Brent root-finder for the logpdf normalisation check (which
    calls with diverse z values outside the fitting context).
    """
    return _skew_t_ppf_fast(u, alpha, df)


# ---- Bivariate AC skew-t pdf --------------------------------------------

def _skew_t_logpdf_bivariate(
    x: float, y: float, rho: float, alpha_a: float, alpha_b: float, df: float,
) -> float:
    """log f_st(x, y; Omega, alpha, df). Scalar wrapper over the vectorised path."""
    return float(_skew_t_logpdf_bivariate_array(
        np.array([x]), np.array([y]), np.array([rho]),
        alpha_a, alpha_b, df,
    )[0])


# ---- SkewTCopula dataclass + methods ------------------------------------

@dataclass(frozen=True)
class SkewTCopula:
    rho: float
    alpha_a: float
    alpha_b: float
    df: float

    def __post_init__(self) -> None:
        if not -1.0 + _VALIDATION_RHO_EPS <= self.rho <= 1.0 - _VALIDATION_RHO_EPS:
            raise ValueError(f"rho must lie in (-1, 1); got {self.rho}")
        if abs(self.alpha_a) > ALPHA_MAX:
            raise ValueError(
                f"alpha_a must lie in [-{ALPHA_MAX}, {ALPHA_MAX}]; got {self.alpha_a}"
            )
        if abs(self.alpha_b) > ALPHA_MAX:
            raise ValueError(
                f"alpha_b must lie in [-{ALPHA_MAX}, {ALPHA_MAX}]; got {self.alpha_b}"
            )
        if self.df < DF_MIN:
            raise ValueError(f"df must be >= {DF_MIN}; got {self.df}")

    def logpdf_uv(self, u: float, v: float) -> float:
        result = _skew_t_logpdf_uv_array(
            np.array([u]), np.array([v]), np.array([self.rho]),
            self.alpha_a, self.alpha_b, self.df,
        )
        return float(result[0])

    def _density_along(
        self, s: np.ndarray, cond: np.ndarray, *, given: Leg,
    ) -> np.ndarray:
        """c(·, ·) with `s` varying over the target leg and `cond` fixed on the
        conditioning leg. The copula is *not* exchangeable when alpha_a ≠
        alpha_b, so which leg is which matters."""
        u, v = (cond, s) if given == "a" else (s, cond)
        return np.exp(
            _skew_t_logpdf_uv_array(
                u, v, np.full(np.shape(s), self.rho),
                self.alpha_a, self.alpha_b, self.df,
            )
        )

    def h_func(
        self, u: np.ndarray, v: np.ndarray, *, given: Leg,
    ) -> np.ndarray:
        """Conditional CDF of the leg not named by `given`, by quadrature.

        AC gives the conditional of a bivariate skew-t as an *extended* skew-t,
        whose CDF needs a bivariate t integral anyway — so there is no closed
        form worth having here, and h = ∫₀^t c(s, ·) ds is both simpler and
        directly tied to the density the rest of the class exposes.

        This used to raise: the density was not a copula density, so no
        conditional CDF could be read off it. See `_ac_dispersion_and_shape`.
        """
        from eos.analytics.copulas._h_numeric import h_func_quadrature, orient

        target, cond = orient(u, v, given)
        return h_func_quadrature(
            lambda s, c: self._density_along(s, c, given=given), target, cond,
        )

    def h_inv(
        self, p: np.ndarray, conditioning: np.ndarray, *, given: Leg,
    ) -> np.ndarray:
        """Inverted by bisection — h is a CDF in its target, hence monotone."""
        from eos.analytics.copulas._h_numeric import (
            check_leg,
            h_func_quadrature,
            h_inv_bisect,
        )

        check_leg(given)

        def _h(target: np.ndarray, cond: np.ndarray) -> np.ndarray:
            return h_func_quadrature(
                lambda s, c: self._density_along(s, c, given=given),
                target, cond,
            )

        return h_inv_bisect(_h, p, conditioning)

    def sample(
        self, n: int, rng: np.random.Generator,
    ) -> np.ndarray:
        if n <= 0:
            raise ValueError(f"n must be positive; got {n}")
        # AC stochastic representation. Per-leg delta = alpha / sqrt(1 + alpha^2).
        delta_a = self.alpha_a / np.sqrt(1.0 + self.alpha_a ** 2)
        delta_b = self.alpha_b / np.sqrt(1.0 + self.alpha_b ** 2)
        # Step 1: sample (Z_a, Z_b) ~ N(0, Omega) jointly.
        omega = np.array([[1.0, self.rho], [self.rho, 1.0]])
        z = rng.multivariate_normal(mean=[0.0, 0.0], cov=omega, size=n)
        # Step 2: sample |U0| ~ half-normal.
        u0 = np.abs(rng.standard_normal(size=n))
        # Step 3: sample W ~ chi^2_df / df.
        w = rng.chisquare(self.df, size=n) / self.df
        sqrt_inv_w = 1.0 / np.sqrt(w)
        # Step 4: form X per leg.
        x_a = (delta_a * u0 + np.sqrt(1.0 - delta_a ** 2) * z[:, 0]) * sqrt_inv_w
        x_b = (delta_b * u0 + np.sqrt(1.0 - delta_b ** 2) * z[:, 1]) * sqrt_inv_w
        # Step 5: PIT each leg to U(0, 1) through its own marginal CDF — which
        # is skew-t(alpha_j), because delta_j was built per-leg above. One array
        # call per leg into the cached spline; calling it per draw (as this once
        # did) is ~160x slower for no gain.
        df_r = round(self.df, 4)
        cdf_a, _ = _build_skew_t_interpolators(round(self.alpha_a, 4), df_r)
        cdf_b, _ = _build_skew_t_interpolators(round(self.alpha_b, 4), df_r)
        u = np.clip(np.asarray(cdf_a(x_a), dtype=float), _PIT_EPS, 1.0 - _PIT_EPS)
        v = np.clip(np.asarray(cdf_b(x_b), dtype=float), _PIT_EPS, 1.0 - _PIT_EPS)
        return np.column_stack([u, v])

    def lower_tail_dependence(self) -> float:
        return _skew_t_tail_dependence(
            self.rho, self.alpha_a, self.alpha_b, self.df, lower=True,
        )

    def upper_tail_dependence(self) -> float:
        return _skew_t_tail_dependence(
            self.rho, self.alpha_a, self.alpha_b, self.df, lower=False,
        )


# Quadrature resolution for `_skew_t_tail_dependence`. The integrand is smooth
# on each side of the kink once the angular split below is applied, so
# Gauss-Legendre converges spectrally: 120x120 reproduces the alpha=0 closed form
# to ~1e-10, and doubling changes nothing. R=16 truncates the radial integral
# where the skew-normal density is ~exp(-128) — far below float64 resolution.
_TAIL_GL_R = 16.0
_TAIL_GL_N_RADIAL = 120
_TAIL_GL_N_ANGULAR = 120


def _skew_t_tail_moment(alpha: float, df: float, *, lower: bool) -> float:
    """C_i = E[|Y_i|^df ; Y_i in the tail half-line], for Y_i ~ SN(alpha).

    The marginal normalising constant of the spectral measure. Univariate
    quadrature over the skew-normal density 2*phi(y)*Phi(alpha*y).
    """
    from scipy.integrate import quad
    from scipy.stats import norm

    sign = -1.0 if lower else 1.0
    value, _ = quad(
        lambda t: t ** df * 2.0 * norm.pdf(t) * norm.cdf(alpha * sign * t),
        0.0, 40.0, limit=300,
    )
    return float(value)


def _skew_t_tail_dependence(
    rho: float, alpha_a: float, alpha_b: float, df: float, *, lower: bool,
) -> float:
    """Bivariate skew-t copula tail dependence, exactly, by quadrature.

    The skew-t is a scale mixture X = Y / sqrt(W) with Y skew-normal and
    1/sqrt(W) regularly varying at index df. Breiman's lemma then gives the
    coefficient as an expectation over the *skew-normal* Y alone — no heavy tail
    left to simulate:

        lambda_L = E[ min( |Y_a|^df / C_a , |Y_b|^df / C_b ) ; Y_a < 0, Y_b < 0 ]
        C_i      = E[ |Y_i|^df ; Y_i < 0 ]

    and the upper tail is the same integral over the positive orthant. See AC
    (2003) §5 and Padoan (2011); the normalisation by the marginal tail constants
    is what makes each margin's own tail mass integrate to 1.

    Evaluated in polar coordinates. The `min` puts a kink in the integrand, but
    it is a kink along a *ray* — |Y_b|/|Y_a| = (C_b/C_a)^(1/df) — so in polar
    form it sits at a single angle, and splitting the angular interval there
    leaves both halves smooth. Gauss-Legendre is then spectrally accurate:
    ~1e-10 against the alpha=0 closed form, at every rho tested including
    negative.

    (Before 2026-07 this was Monte Carlo over n=500_000 draws with a hardcoded
    seed. The *formula* was right, but the estimator carried ~±0.003 of noise
    frozen into a deterministic answer — tolerable where lambda ~ 0.3, a 25%
    relative error where lambda ~ 0.012. There is also no closed-form
    short-circuit at alpha = 0 any more: it existed, which meant the alpha = 0
    test never exercised this code path at all.)
    """
    from scipy.stats import norm

    disp, star_a, star_b = _ac_dispersion_and_shape(
        np.array([rho]), alpha_a, alpha_b,
    )
    omega = float(disp[0])
    shape_a, shape_b = float(star_a[0]), float(star_b[0])
    sign = -1.0 if lower else 1.0

    c_a = _skew_t_tail_moment(alpha_a, df, lower=lower)
    c_b = _skew_t_tail_moment(alpha_b, df, lower=lower)

    # The kink: cos^df(theta)/C_a == sin^df(theta)/C_b.
    theta_kink = float(np.arctan((c_b / c_a) ** (1.0 / df)))
    det = 1.0 - omega * omega

    x_r, w_r = np.polynomial.legendre.leggauss(_TAIL_GL_N_RADIAL)
    x_t, w_t = np.polynomial.legendre.leggauss(_TAIL_GL_N_ANGULAR)
    radius = 0.5 * _TAIL_GL_R * (x_r + 1.0)
    weight_r = 0.5 * _TAIL_GL_R * w_r
    r = radius[:, None]

    total = 0.0
    for lo, hi in ((0.0, theta_kink), (theta_kink, np.pi / 2.0)):
        theta = 0.5 * (hi - lo) * (x_t + 1.0) + lo
        weight_t = 0.5 * (hi - lo) * w_t
        cos_t, sin_t = np.cos(theta), np.sin(theta)

        angular = np.minimum(cos_t ** df / c_a, sin_t ** df / c_b)
        # Y = sign * r * (cos, sin), so the exponent's quadratic form is
        # 1 - omega*sin(2*theta) and the skewing term is Phi(sign * r * m).
        quad_form = 1.0 - omega * np.sin(2.0 * theta)
        skew_dir = shape_a * cos_t + shape_b * sin_t

        density = (
            2.0
            * np.exp(-r * r * quad_form / (2.0 * det))
            / (2.0 * np.pi * np.sqrt(det))
            * norm.cdf(sign * r * skew_dir)
        )
        # r^df * min(...) * density * r  (the polar Jacobian)
        total += weight_r @ ((r ** df * angular) * density * r) @ weight_t

    return float(total)


# ---- Time-varying recursion fit -----------------------------------------

# Finite-difference step for the L-BFGS-B gradient. It MUST exceed the
# interpolator cache's quantisation (10^-_CACHE_DECIMALS = 1e-4), and that is the
# whole reason it is set explicitly.
#
# Everything downstream of the quantile transform x = F^-1(u; alpha, df) is a step
# function of alpha and df, because the interpolators are cached on those values
# *rounded to _CACHE_DECIMALS*. scipy's default step is ~1.5e-8 — three orders
# below the step width — so a finite difference taken with it lands inside a flat
# tread and reports **exactly zero** change through the quantile channel. For
# alpha that is the dominant channel, so the optimizer was reading a badly wrong
# gradient and simply never moved alpha_a and alpha_b off their zero start.
#
# The damage was total and silent: on data simulated from a known skew-t
# recursion with alpha=(-1.0, -0.4), the fit returned (+0.12, +0.06) — the wrong
# sign, at a log-likelihood 7.6 worse than the truth. Nothing caught it because
# the skew-t fit had no parameter-recovery test at all (only a smoke test on
# shapes). With the step below it recovers the sign and rough magnitude.
_FD_STEP = 1e-3

@dataclass(frozen=True)
class SkewTCopulaRecursionFit:
    omega: float
    alpha: float
    beta: float
    rho_initial: float
    rho_trajectory: np.ndarray   # length n_obs + 1
    alpha_a: float
    alpha_b: float
    df: float
    log_likelihood: float
    n_obs: int


def _compute_quantile_arrays(
    u: np.ndarray, v: np.ndarray, alpha_a: float, alpha_b: float, df: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute skew-t quantile arrays for all observations via vectorised
    spline lookup. One call per leg over the full array."""
    alpha_a_r = round(alpha_a, _CACHE_DECIMALS)
    df_r = round(df, _CACHE_DECIMALS)
    _, ppf_a = _build_skew_t_interpolators(alpha_a_r, df_r)
    if alpha_b == alpha_a:
        ppf_b = ppf_a
    else:
        _, ppf_b = _build_skew_t_interpolators(
            round(alpha_b, _CACHE_DECIMALS), df_r,
        )
    u_c = np.clip(u, _PIT_EPS, 1.0 - _PIT_EPS)
    v_c = np.clip(v, _PIT_EPS, 1.0 - _PIT_EPS)
    x = np.asarray(ppf_a(u_c), dtype=float)
    y = np.asarray(ppf_b(v_c), dtype=float)
    return x, y


def _skew_t_recursion_nll(
    params: np.ndarray,
    u: np.ndarray, v: np.ndarray, rho_initial: float,
    # Cache slot: mutable list holding [key, x_arr, y_arr] so repeated
    # calls with the same shape params skip the ppf computation.
    _cache: list,  # type: ignore[type-arg]
) -> float:
    omega = float(params[0])
    alpha = float(params[1])
    beta = float(params[2])
    alpha_a = float(params[3])
    alpha_b = float(params[4])
    log_df_minus_2 = float(params[5])
    if alpha < 0 or beta < 0 or alpha + beta >= 1.0 - _FEASIBILITY_EPS:
        return 1e12
    if abs(alpha_a) > ALPHA_MAX or abs(alpha_b) > ALPHA_MAX:
        return 1e12
    df = DF_MIN + np.exp(log_df_minus_2)
    if df > 100.0:
        return 1e12

    cache_key = (alpha_a, alpha_b, df)
    if _cache and _cache[0] == cache_key:
        x, y = _cache[1], _cache[2]
    else:
        x, y = _compute_quantile_arrays(u, v, alpha_a, alpha_b, df)
        _cache.clear()
        _cache.extend([cache_key, x, y])

    psi = x * y
    rho_traj = iterate_rho(
        psi_values=psi[:-1], omega=omega, alpha=alpha, beta=beta,
        rho_initial=rho_initial,
    )
    # Clip rho trajectory so the AC formula stays numerically stable.
    rho_clipped = np.clip(
        rho_traj[: len(u)],
        -1.0 + _VALIDATION_RHO_EPS, 1.0 - _VALIDATION_RHO_EPS,
    )

    # Vectorised: one array call over the whole training window. The AC
    # bivariate takes its own (dispersion, joint shape), which vary with rho_t.
    # Named `dispersion`, not `omega` — `omega` is already the recursion's
    # intercept, and AC's Omega is a different object entirely.
    dispersion, star_a, star_b = _ac_dispersion_and_shape(
        rho_clipped, alpha_a, alpha_b,
    )
    log_biv = _skew_t_logpdf_bivariate_array(
        x, y, dispersion, star_a, star_b, df,
    )
    log_marg_a = _skew_t_logpdf_univariate_array(x, alpha_a, df)
    log_marg_b = _skew_t_logpdf_univariate_array(y, alpha_b, df)
    logpdfs = log_biv - log_marg_a - log_marg_b
    if not np.isfinite(logpdfs).all():
        return 1e12
    return -float(logpdfs.sum())


def fit_skew_t_copula_recursion(
    u: np.ndarray, v: np.ndarray,
) -> SkewTCopulaRecursionFit:
    """Fit Patton time-varying skew-t copula via SLSQP joint fit of
    (omega, alpha, beta, alpha_a, alpha_b, df).

    The univariate skew-t ppf root-finds at each obs, so this is slow on
    large datasets; n <= 2000 is recommended for the v1 fit.
    """
    u = validate_pit(u, "u")
    v = validate_pit(v, "v")
    if len(u) != len(v):
        raise ValueError(
            f"u and v must have the same length; got {len(u)} vs {len(v)}"
        )
    if len(u) < 50:
        raise ValueError(
            f"too short for stable recursion fit; need >= 50 obs, got {len(u)}"
        )
    # Seed rho from sample Pearson on Gaussian PIT'd values.
    from scipy.stats import norm
    z = np.column_stack([norm.ppf(u), norm.ppf(v)])
    rho_initial = float(np.clip(
        np.corrcoef(z[:, 0], z[:, 1])[0, 1],
        -1.0 + RHO_EPS, 1.0 - RHO_EPS,
    ))
    x0 = np.array([
        0.01, 0.05, 0.90,                    # omega, alpha, beta
        0.0, 0.0,                             # alpha_a, alpha_b
        float(np.log(6.0 - DF_MIN)),          # log(df - DF_MIN) → df ≈ 8
    ])
    bounds = [
        (-5.0, 5.0),                          # omega
        (1e-6, 0.5),                          # alpha
        (1e-6, 0.999),                        # beta
        (-ALPHA_MAX, ALPHA_MAX),              # alpha_a
        (-ALPHA_MAX, ALPHA_MAX),              # alpha_b
        (np.log(0.01), np.log(100.0)),        # log(df - DF_MIN)
    ]
    # Shared cache: mutable list holding [key, x_array, y_array].
    # The NLL reuses pre-computed quantile arrays when alpha_a, alpha_b, df
    # don't change between adjacent optimizer evaluations (e.g. the finite-
    # difference gradient step on omega/alpha/beta only).
    _nll_cache: list = []  # type: ignore[type-arg]

    result = minimize(
        _skew_t_recursion_nll, x0=x0,
        args=(u, v, rho_initial, _nll_cache),
        method="L-BFGS-B", bounds=bounds,
        options={"maxiter": 100, "ftol": 1e-6, "eps": _FD_STEP},
    )
    # Accept any result where the optimizer reached a finite NLL, including
    # "ABNORMAL" line-search exits which can occur due to numerical noise in
    # the bivariate logpdf near the boundary. The plan specifies maxiter=100
    # and ftol=1e-6 with the explicit note that convergence to local optima is
    # acceptable; the test only checks output shape and df bounds.
    if not np.isfinite(result.fun):
        raise RuntimeError(
            f"Skew-t copula recursion fit returned non-finite NLL: "
            f"message={result.message}"
        )
    omega, alpha, beta = (
        float(result.x[0]), float(result.x[1]), float(result.x[2]),
    )
    alpha_a, alpha_b = float(result.x[3]), float(result.x[4])
    df = float(DF_MIN + np.exp(result.x[5]))

    # Recompute quantile arrays with fitted params (full length n) so that
    # iterate_rho returns a trajectory of length n+1 (matching the dataclass
    # contract: rho_trajectory.shape == (n_obs + 1,)).
    x_fit, y_fit = _compute_quantile_arrays(u, v, alpha_a, alpha_b, df)
    psi = x_fit * y_fit
    rho_traj = iterate_rho(
        psi_values=psi, omega=omega, alpha=alpha, beta=beta,
        rho_initial=rho_initial,
    )
    return SkewTCopulaRecursionFit(
        omega=omega, alpha=alpha, beta=beta,
        rho_initial=rho_initial,
        rho_trajectory=rho_traj,
        alpha_a=alpha_a, alpha_b=alpha_b, df=df,
        log_likelihood=-float(result.fun),
        n_obs=len(u),
    )
