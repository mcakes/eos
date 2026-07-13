"""Goodness-of-fit for a joint density forecast, via the Rosenblatt transform.

The whole layer rests on one fact. If the data really came from the forecast
density, then the Rosenblatt transform of the observations is i.i.d.
Uniform(0,1)^2 — independent across the two components *and* across time. So
every question about whether a copula fits becomes a question about whether a
pile of numbers is uniform, which is a solved problem.

Three tests, because a copula can be wrong in three different ways:

- **Uniformity of each component** (Kolmogorov–Smirnov). z1 = u1 is the
  marginal PIT of leg a and says nothing about the copula. z2 = h(u2 | u1) is
  the conditional PIT, and it is the one that moves when the dependence is
  misspecified.
- **Omnibus** (Cramér–von Mises). Following Breymann, Dias & Embrechts (2003):
  collapse the pair to W = Φ⁻¹(z1)² + Φ⁻¹(z2)², which is χ²₂ under the null,
  then S = F_χ²₂(W) is uniform. One number for the whole joint.
- **Serial structure** (Berkowitz). The tests above are blind to ordering — a
  volatility model that badly misses its own dynamics still leaves uniform
  PITs, just autocorrelated ones. Berkowitz's likelihood-ratio test on the
  normal scores of S catches that.

Kolmogorov–Smirnov and Cramér–von Mises are used in preference to the
tail-sensitive Anderson–Darling for a boring reason: SciPy gives both an exact
p-value against a *fully specified* null, which is the situation here (the
copula's parameters are not re-estimated from the PITs), and it does not give
one for Anderson–Darling.

**Reading a rejection.** The three EDF statistics are functions of the order
statistics alone, so they cannot see the ordering of the sample — but their
p-values still assume it is i.i.d. Serial dependence therefore does not merely
escape them, it *invalidates* them: an autocorrelated PIT series inflates the
KS statistic and gets rejected even when its margins are exactly uniform. So
read `berkowitz` first. If it rejects, the dynamics are wrong and the other
p-values cannot be taken at face value; only once it passes does a KS rejection
cleanly indict the distribution.

**What is under test.** `rosenblatt_pit_path` runs the transform on the
parametric PITs of a forecast path, so a rejection indicts the whole density —
marginals included. To isolate the copula, feed pseudo-observations (empirical
ranks) through `copulas.rosenblatt` and pass the result to `rosenblatt_gof`
directly; that takes the marginals out of the picture by construction.
"""
from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.stats import chi2, cramervonmises, kstest, norm, spearmanr

from eos.analytics.copulas.rosenblatt import rosenblatt
from eos.analytics.density.pairwise import BivariateDensityForecast
from eos.analytics.forecasters.base import (
    DensityPathForecaster,
    FittedPairwiseDensity,
)

# Φ⁻¹ is infinite at 0 and 1, and an h-function legitimately returns exactly
# those values when the conditioning value is extreme. Clip rather than drop:
# discarding the observations that most strongly reject the model would be a
# test that flatters the model.
_PIT_EPS = 1e-9

# Berkowitz burns one observation to condition on and estimates three
# parameters. Below this the asymptotic χ²₃ is not worth quoting, and the
# EDF tests are near-powerless anyway.
_MIN_OBS = 20

# Berkowitz's LR test has 3 restrictions: mean 0, variance 1, no AR(1) term.
_BERKOWITZ_DF = 3

# A genuine PIT series has variance ~1 in normal space. Below this it is constant
# up to floating point.
_DEGENERATE_VAR = 1e-12


@dataclass(frozen=True)
class GofTest:
    """One test's statistic and its p-value under the null of a correct model.

    A *small* p-value rejects the forecast. There is no `reject` flag on
    purpose — the threshold is the caller's to choose, and baking in 0.05
    would invite it to be read as a verdict rather than a level.
    """

    statistic: float
    p_value: float


@dataclass(frozen=True)
class RosenblattGOF:
    """The full diagnostic panel for one Rosenblatt-transformed sample."""

    n: int
    uniformity_z1: GofTest
    uniformity_z2: GofTest
    omnibus: GofTest
    independence: GofTest
    berkowitz: GofTest

    def to_frame(self) -> pd.DataFrame:
        """Long-form table — one row per test. Convenient to print or plot."""
        rows = [
            ("uniformity_z1", self.uniformity_z1),
            ("uniformity_z2", self.uniformity_z2),
            ("omnibus", self.omnibus),
            ("independence", self.independence),
            ("berkowitz", self.berkowitz),
        ]
        return pd.DataFrame(
            [
                {"test": name, "statistic": t.statistic, "p_value": t.p_value}
                for name, t in rows
            ],
            columns=["test", "statistic", "p_value"],
        )


def _validate_z(z: np.ndarray) -> np.ndarray:
    arr = np.asarray(z, dtype=float)
    if arr.ndim != 2 or arr.shape[1] != 2:
        raise ValueError(f"z must have shape (n, 2); got {arr.shape}")
    if not np.isfinite(arr).all():
        raise ValueError("z must be finite (no NaN or inf)")
    if arr.min() < 0.0 or arr.max() > 1.0:
        raise ValueError("z entries must lie in [0, 1]")
    if arr.shape[0] < _MIN_OBS:
        raise ValueError(
            f"need at least {_MIN_OBS} observations to test; got {arr.shape[0]}"
        )
    return arr


def normal_scores(u: np.ndarray) -> np.ndarray:
    """Φ⁻¹ of uniforms, clipped off the boundary so the result stays finite."""
    arr = np.asarray(u, dtype=float)
    return np.asarray(norm.ppf(np.clip(arr, _PIT_EPS, 1.0 - _PIT_EPS)), dtype=float)


def omnibus_pit(z: np.ndarray) -> np.ndarray:
    """Breymann–Dias–Embrechts: collapse each Rosenblatt pair to one uniform.

    W = Φ⁻¹(z1)² + Φ⁻¹(z2)² is a sum of two squared independent standard
    normals under the null, hence χ²₂; pushing it through that CDF returns it
    to Uniform(0,1). Squaring is what makes this sensitive to the *joint* tail:
    a pair that is individually unremarkable but jointly extreme lands far out
    in W, which is exactly the failure a Gaussian copula makes on real returns.
    """
    arr = _validate_z(z)
    eta = normal_scores(arr)
    w = np.sum(eta**2, axis=1)
    return np.asarray(chi2.cdf(w, df=2), dtype=float)


def _berkowitz(s: np.ndarray) -> GofTest:
    """LR test that η = Φ⁻¹(s) is i.i.d. N(0, 1) against a Gaussian AR(1).

    Conditional (rather than exact) likelihood: the first observation is used
    only as a regressor, and both the restricted and unrestricted likelihoods
    are taken over t = 2..n, so the pair stays nested and the LR keeps its
    χ²₃ limit. The difference from the exact likelihood is O(1/n), which is
    below the resolution of the test at any n where the test is worth running.
    """
    eta = normal_scores(s)
    # A constant series makes the design matrix rank-deficient, and lstsq answers
    # that with a min-norm solution whose residual variance is roundoff rather
    # than zero — so the sigma2 guard below would never fire. Catch it here, where
    # the diagnosis is unambiguous: every observation landed at the same quantile,
    # which is degenerate input rather than a merely misspecified model.
    if float(np.var(eta)) < _DEGENERATE_VAR:
        raise ValueError(
            "Berkowitz cannot run: the omnibus PIT series is constant, which is "
            "degenerate input rather than a misspecified model"
        )

    y = eta[1:]
    lagged = eta[:-1]
    m = y.size

    design = np.column_stack([np.ones(m), lagged])
    beta, *_ = np.linalg.lstsq(design, y, rcond=None)
    resid = y - design @ beta
    sigma2 = float(resid @ resid) / m
    if sigma2 <= 0.0:
        raise ValueError(
            "Berkowitz cannot run: the omnibus PIT series is degenerate — an "
            "exact affine function of its own lag, leaving no residual variance"
        )

    # Unrestricted: N(mu + rho*lag, sigma2). Restricted: N(0, 1).
    loglik_unrestricted = -0.5 * m * float(np.log(2.0 * np.pi * sigma2)) - 0.5 * m
    loglik_restricted = -0.5 * m * float(np.log(2.0 * np.pi)) - 0.5 * float(y @ y)
    lr = 2.0 * (loglik_unrestricted - loglik_restricted)

    # A negative LR means the restricted fit beat the unrestricted one, which
    # cannot happen for nested models and would signal a numerical failure.
    lr = max(lr, 0.0)
    return GofTest(
        statistic=lr, p_value=float(chi2.sf(lr, df=_BERKOWITZ_DF)),
    )


def rosenblatt_gof(z: np.ndarray) -> RosenblattGOF:
    """Test whether `z` (n, 2) is i.i.d. Uniform(0,1)² — i.e. whether the
    copula it came from is the copula that generated the data.

    `z` is the output of `copulas.rosenblatt`, either on parametric PITs
    (see `rosenblatt_pit_path`) or on pseudo-observations.
    """
    arr = _validate_z(z)
    z1, z2 = arr[:, 0], arr[:, 1]

    # Berkowitz first: it is the only test that rejects degenerate input outright,
    # and running it up front means the panel fails there rather than part-way
    # through, on statistics that were never going to mean anything.
    s = omnibus_pit(arr)
    berkowitz = _berkowitz(s)

    ks1 = kstest(z1, "uniform")
    ks2 = kstest(z2, "uniform")
    cvm = cramervonmises(s, "uniform")
    rho, rho_p = spearmanr(z1, z2)

    return RosenblattGOF(
        n=int(arr.shape[0]),
        uniformity_z1=GofTest(float(ks1.statistic), float(ks1.pvalue)),
        uniformity_z2=GofTest(float(ks2.statistic), float(ks2.pvalue)),
        omnibus=GofTest(float(cvm.statistic), float(cvm.pvalue)),
        independence=GofTest(float(rho), float(rho_p)),
        berkowitz=berkowitz,
    )


def pit_histogram(values: np.ndarray, *, bins: int = 10) -> pd.DataFrame:
    """Bin a PIT series on [0, 1] against its uniform expectation.

    The picture the tests summarise: a U-shape means the forecast is too
    narrow, a hump means too wide, a tilt means the mean is off.
    """
    arr = np.asarray(values, dtype=float)
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError(f"values must be a non-empty 1-D array; got shape {arr.shape}")
    if not np.isfinite(arr).all():
        raise ValueError("values must be finite (no NaN or inf)")
    if arr.min() < 0.0 or arr.max() > 1.0:
        raise ValueError("values must lie in [0, 1]")
    if bins < 1:
        raise ValueError(f"bins must be positive; got {bins}")

    edges = np.linspace(0.0, 1.0, bins + 1)
    counts, _ = np.histogram(arr, bins=edges)
    return pd.DataFrame({
        "bin_left": edges[:-1],
        "bin_right": edges[1:],
        "count": counts.astype(int),
        "expected": np.full(bins, arr.size / bins),
    })


def marginal_pit(
    forecast: BivariateDensityForecast, observation: np.ndarray,
) -> np.ndarray:
    """(u, v) — the observation's probability-integral transform under the
    forecast's own marginals.

    Positional, like the scorers in `density_likelihood`: `observation[0]` is
    leg a, `observation[1]` leg b.
    """
    obs = np.asarray(observation, dtype=float)
    if obs.ndim != 1 or obs.shape[0] != 2:
        raise ValueError(
            f"observation must be 1-D of length 2; got shape {obs.shape}"
        )
    if not np.isfinite(obs).all():
        raise ValueError("observation must be finite")
    za = (obs[0] - forecast.mu_a) / forecast.sigma_a
    zb = (obs[1] - forecast.mu_b) / forecast.sigma_b
    return np.asarray(norm.cdf([za, zb]), dtype=float)


def rosenblatt_pit_path(
    returns_test: pd.DataFrame,
    *,
    forecaster: DensityPathForecaster,
    fit: FittedPairwiseDensity,
) -> pd.DataFrame:
    """Roll the forecaster over the test set and Rosenblatt-transform each
    realised return under the density that was predicted for it.

    Returns a frame indexed by timestamp with columns z1, z2 — feed it to
    `rosenblatt_gof`. Sibling of `evaluate_density_path_rolling`: same loop,
    but it accumulates a transformed sample instead of scoring each step, so
    the test lands on the path as a whole.

    Raises `NotImplementedError` if the copula has no h-function — which is a
    true answer, not a gap: a family whose conditional CDF cannot be written
    down cannot be checked this way.
    """
    if returns_test.shape[1] != 2:
        raise ValueError(
            f"returns_test must have exactly 2 columns; got {returns_test.shape[1]}"
        )
    steps: Iterator[tuple[pd.Timestamp, BivariateDensityForecast]] = (
        forecaster.forecast_path(fit, returns_test)
    )
    stamps: list[pd.Timestamp] = []
    rows: list[np.ndarray] = []
    for ts, density in steps:
        uv = marginal_pit(density, returns_test.loc[ts].to_numpy(dtype=float))
        rows.append(rosenblatt(density.copula, uv[None, :])[0])
        stamps.append(ts)

    if not rows:
        return pd.DataFrame(columns=["z1", "z2"], dtype=float)
    return pd.DataFrame(
        np.vstack(rows), index=pd.Index(stamps, name=returns_test.index.name),
        columns=["z1", "z2"],
    )
