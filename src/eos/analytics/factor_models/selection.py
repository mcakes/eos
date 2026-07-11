"""How many factors are actually there?

Three estimators, deliberately reported together. They rest on different nulls,
and when they disagree that disagreement is information about the data rather
than a defect in the code:

* **Marchenko-Pastur** asks which eigenvalues escape the bulk that pure noise
  would produce. Its null assumes i.i.d. entries with a *single* noise level, so
  it breaks in two ways that matter. Fat tails widen the true bulk. And so does
  heteroskedastic idiosyncratic variance — real assets do not share one noise
  level, the bulk becomes a mixture of MP laws, and the estimator reads the
  spread as extra factors. In `tests/test_selection.py` a three-factor panel with
  varying idiosyncratic variance makes it report sixteen.
* **Ahn-Horenstein** looks for the largest gap in the spectrum. No distributional
  assumption, no tuning, but it needs a clean separation to find. Notably robust
  to both failures above, because a gap is a gap.
* **Parallel analysis** permutes each column independently and compares against
  the resulting empirical null. Permutation preserves every marginal exactly, so
  fat tails and per-asset variances live *inside* the null rather than being
  assumed away. Costs a hundred eigendecompositions and is worth it.

Devolatising first (see `estimators.volatility`) removes one of MP's two problems
but not the other: it equalises variance through time, not across assets.

And a fourth thing nobody reports: whether a detected factor's *eigenvector*
carries any information. It usually does not, near the threshold. See
`spike_diagnostic`.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from eos.domain.matrices import CorrelationMatrix


def marchenko_pastur_edge(q: float, noise_variance: float = 1.0) -> float:
    """Asymptotic upper edge of the noise bulk: sigma^2 (1 + sqrt(q))^2, q = N/T.

    This is a limit, and at finite N the largest noise eigenvalue fluctuates
    *above* it about half the time. Counting eigenvalues against this edge
    therefore reports a spurious factor on pure noise roughly as often as not.
    Use `bulk_edge` unless you specifically want the asymptotic quantity.
    """
    if q <= 0:
        raise ValueError("q must be positive")
    return float(noise_variance * (1.0 + np.sqrt(q)) ** 2)


# Tracy-Widom (beta=1) quantiles, tabulated. There is no closed form.
_TRACY_WIDOM_QUANTILES = {0.90: 0.4501, 0.95: 0.9793, 0.99: 2.0234}


def tracy_widom_edge(
    n_assets: int, n_obs: int, noise_variance: float = 1.0, *, quantile: float = 0.95
) -> float:
    """A finite-sample bulk edge: the `quantile` point of the largest noise eigenvalue.

    The top eigenvalue of a pure-noise Wishart matrix does not sit at the
    Marchenko-Pastur edge; it fluctuates around it, with Tracy-Widom law and a
    scale of order N^(-2/3). Ignoring that is why naive Marchenko-Pastur counting
    finds a factor in white noise: with N=100, T=1000 the asymptotic edge is
    1.7325 and the observed maximum is 1.7328.

    Centring and scaling per Johnstone (2001).
    """
    if quantile not in _TRACY_WIDOM_QUANTILES:
        raise ValueError(f"tabulated quantiles are {sorted(_TRACY_WIDOM_QUANTILES)}")

    dof = n_obs - 1
    root_t, root_n = np.sqrt(dof), np.sqrt(n_assets)
    centre = (root_t + root_n) ** 2
    scale = (root_t + root_n) * (1.0 / root_t + 1.0 / root_n) ** (1.0 / 3.0)

    threshold = centre + _TRACY_WIDOM_QUANTILES[quantile] * scale
    return float(noise_variance * threshold / dof)


def bulk_edge(
    n_assets: int,
    n_obs: int,
    noise_variance: float = 1.0,
    *,
    finite_sample: bool = True,
    quantile: float = 0.95,
) -> float:
    """Where the noise stops. Finite-sample corrected by default."""
    if finite_sample:
        return tracy_widom_edge(n_assets, n_obs, noise_variance, quantile=quantile)
    return marchenko_pastur_edge(n_assets / n_obs, noise_variance)


def detection_threshold(n_assets: int, n_obs: int) -> float:
    """Minimum signal strength, sum(beta^2), for a factor to be recoverable at all.

    The Baik-Ben Arous-Peche transition: a population spike of size `lambda` in a
    correlation matrix separates from the noise bulk if and only if
    `lambda > sqrt(N/T)`. Below it, the sample eigenvalue sticks at the bulk edge
    and the estimated eigenvector is *asymptotically orthogonal* to the truth —
    not noisy, orthogonal. It carries nothing.

    The signal is `sum_i beta_i^2` over the assets that load on the factor: how
    many names carry it, times how hard they load. Adding assets that do not load
    on it raises N — and therefore this threshold — while contributing no signal.
    Which is exactly why widening the universe helps the market factor and hurts
    every narrow one.
    """
    return float(np.sqrt(n_assets / n_obs))


@dataclass(frozen=True)
class SpikeDiagnostic:
    """What a detected eigenvalue is worth."""

    sample_eigenvalue: float
    population_spike: float | None
    squared_overlap: float | None
    """|<estimated eigenvector, true eigenvector>|^2, in [0, 1]. `None` below the
    transition, where it is zero."""

    @property
    def is_recoverable(self) -> bool:
        return self.squared_overlap is not None


def spike_diagnostic(
    sample_eigenvalue: float, q: float, *, noise_variance: float = 1.0
) -> SpikeDiagnostic:
    """Invert the spiked-covariance map to say how much of an eigenvector is real.

    Above the transition the sample eigenvalue is inflated by a known amount,

        lambda_hat = (1 + lambda)(1 + q / lambda)

    which is a quadratic in `lambda` and therefore invertible. The overlap between
    the estimated and true eigenvector then follows in closed form:

        |<v_hat, v>|^2 = (1 - q / lambda^2) / (1 + q / lambda)

    Worth internalising how brutal this is. Take q = 1, where the detection
    threshold is a population spike of 1 and the bulk edge sits at 4. A spike of
    2 — double the threshold — surfaces as a sample eigenvalue of 4.5, is flagged
    as a factor by every counting test, and has a squared overlap of exactly 0.5.
    Half of that loading vector is estimation noise.

    Note the asymmetry between the two numbers. A sample eigenvalue of 4 is *at*
    the bulk edge, not comfortably outside it, and its overlap is zero. Detection
    and estimation are separated by a wide margin, and eigenvalue-counting tests
    only ever tell you about the first.
    """
    scaled = sample_eigenvalue / noise_variance
    excess = scaled - 1.0 - q

    # lambda^2 - excess*lambda + q = 0 has a real root iff excess >= 2*sqrt(q),
    # which is precisely the BBP condition.
    if excess <= 0 or excess**2 < 4.0 * q:
        return SpikeDiagnostic(sample_eigenvalue, None, None)

    spike = (excess + np.sqrt(excess**2 - 4.0 * q)) / 2.0
    overlap = (1.0 - q / spike**2) / (1.0 + q / spike)

    return SpikeDiagnostic(
        sample_eigenvalue=sample_eigenvalue,
        population_spike=float(spike * noise_variance),
        squared_overlap=float(np.clip(overlap, 0.0, 1.0)),
    )


def fit_noise_variance(
    eigenvalues: np.ndarray,
    n_obs: int,
    *,
    finite_sample: bool = True,
    quantile: float = 0.95,
    max_iter: int = 20,
) -> tuple[float, int]:
    """Jointly estimate the noise level and the number of spikes above it.

    Chicken and egg: the bulk edge depends on the noise variance, and the noise
    variance is the average of the eigenvalues that are *not* spikes. Iterate.

    The market mode makes this necessary rather than optional. It is an enormous
    outlier; leave it in the variance estimate and it inflates sigma^2, pushes the
    edge up, and buries every real sector factor underneath it.
    """
    n_assets = len(eigenvalues)
    retained = 0
    noise = 1.0

    for _ in range(max_iter):
        # trace of a correlation matrix is N, so the bulk carries N - sum(spikes).
        noise = (n_assets - eigenvalues[:retained].sum()) / (n_assets - retained)
        edge = bulk_edge(n_assets, n_obs, noise, finite_sample=finite_sample, quantile=quantile)
        updated = int((eigenvalues > edge).sum())

        if updated == retained:
            break
        if updated >= n_assets:
            raise ValueError("every eigenvalue exceeds the bulk edge; check the input")
        retained = updated

    return float(noise), retained


def ahn_horenstein(eigenvalues: np.ndarray, *, k_max: int | None = None, skip: int = 0) -> int:
    """k that maximises the ratio of consecutive eigenvalues.

    The estimator is the whole method: a factor structure implies a gap between
    the last factor eigenvalue and the first noise eigenvalue, so find the gap.
    No tuning parameters, no distributional null.

    `skip` exists because on equity panels the market mode swamps everything. It
    routinely explains a third of total variance, so the largest gap in the whole
    spectrum is lambda_1 / lambda_2 and the estimator confidently returns 1 — it
    finds the market and stops looking. `skip=1` searches for the gap *below* the
    market and adds it back, answering "how many factors besides the market",
    which is the question anyone estimating sector structure is actually asking.

    The same market mode is why `fit_noise_variance` iterates rather than taking
    the raw mean eigenvalue. It distorts every estimator here; it just distorts
    each one differently.
    """
    if len(eigenvalues) < 2:
        raise ValueError("need at least two eigenvalues")
    if skip < 0 or skip >= len(eigenvalues) - 1:
        raise ValueError(f"skip must be in [0, {len(eigenvalues) - 1})")

    limit = k_max or min(len(eigenvalues) - 1, max(1, len(eigenvalues) // 2))
    if limit <= skip:
        raise ValueError(f"k_max={limit} leaves nothing to search after skip={skip}")

    head, tail = eigenvalues[skip:limit], eigenvalues[skip + 1 : limit + 1]
    ratios = np.divide(head, tail, out=np.full(len(head), -np.inf), where=tail > 1e-12)
    return int(np.argmax(ratios)) + 1 + skip


def parallel_analysis(
    observations: pd.DataFrame,
    *,
    n_permutations: int = 100,
    quantile: float = 0.95,
    seed: int = 0,
) -> tuple[int, np.ndarray]:
    """Horn's parallel analysis. Returns the factor count and the null thresholds.

    Permuting each column independently destroys the cross-sectional dependence
    while preserving every marginal distribution exactly. So the null retains the
    fat tails, the skew, and the vol clustering of the real data, and only the
    correlation structure is gone. That is a far better null than "i.i.d. Gaussian",
    and it is the reason to prefer this over Marchenko-Pastur when you can afford it.

    Counting stops at the first eigenvalue that fails, rather than counting all
    that pass: a lone eigenvalue poking above the null at k = 7 with k = 4..6
    below it is noise, not a seventh factor.
    """
    values = observations.dropna(axis=0, how="any").to_numpy()
    if values.shape[0] < 2:
        raise ValueError("need at least two complete observations")

    rng = np.random.default_rng(seed)
    null = np.empty((n_permutations, values.shape[1]))
    for i in range(n_permutations):
        null[i] = _correlation_eigenvalues(rng.permuted(values, axis=0))

    thresholds = np.quantile(null, quantile, axis=0)
    observed = _correlation_eigenvalues(values)

    passing = observed > thresholds
    retained = int(np.argmin(passing)) if not passing.all() else len(passing)
    return retained, thresholds


def _correlation_eigenvalues(values: np.ndarray) -> np.ndarray:
    centred = values - values.mean(axis=0)
    scale = centred.std(axis=0, ddof=1)
    if np.any(scale == 0):
        raise ValueError("constant column; cannot form a correlation matrix")
    z = centred / scale
    covariance = z.T @ z / (values.shape[0] - 1)
    return np.sort(np.linalg.eigvalsh(covariance))[::-1]


@dataclass(frozen=True)
class FactorCount:
    """Three estimates and the spectrum they came from. Read all three."""

    marchenko_pastur: int
    ahn_horenstein: int
    parallel_analysis: int
    eigenvalues: np.ndarray
    noise_variance: float
    bulk_edge: float
    q: float
    detection_threshold: float

    @property
    def agree(self) -> bool:
        return self.marchenko_pastur == self.ahn_horenstein == self.parallel_analysis

    @property
    def consensus(self) -> int:
        """The median. A defensible default when the three disagree — but if they
        do disagree, look at the spectrum before trusting any single number."""
        return int(np.median([self.marchenko_pastur, self.ahn_horenstein, self.parallel_analysis]))

    def to_frame(self, *, top: int = 10) -> pd.DataFrame:
        """Per-component view: is it above the bulk, and is its eigenvector real?"""
        rows = []
        for i, value in enumerate(self.eigenvalues[:top], start=1):
            diagnostic = spike_diagnostic(float(value), self.q, noise_variance=self.noise_variance)
            rows.append(
                {
                    "component": f"PC{i}",
                    "eigenvalue": float(value),
                    "above_bulk": bool(value > self.bulk_edge),
                    "population_spike": diagnostic.population_spike,
                    "squared_overlap": diagnostic.squared_overlap,
                }
            )
        return pd.DataFrame(rows).set_index("component")


def count_factors(
    correlation: CorrelationMatrix,
    observations: pd.DataFrame,
    *,
    n_permutations: int = 100,
    finite_sample: bool = True,
    seed: int = 0,
) -> FactorCount:
    """Run all three estimators against the same spectrum."""
    eigenvalues = correlation.eigenvalues
    n_assets, n_obs = correlation.n_assets, correlation.n_obs

    noise, mp_count = fit_noise_variance(eigenvalues, n_obs, finite_sample=finite_sample)
    pa_count, _ = parallel_analysis(observations, n_permutations=n_permutations, seed=seed)

    return FactorCount(
        marchenko_pastur=mp_count,
        ahn_horenstein=ahn_horenstein(eigenvalues),
        parallel_analysis=pa_count,
        eigenvalues=eigenvalues,
        noise_variance=noise,
        bulk_edge=bulk_edge(n_assets, n_obs, noise, finite_sample=finite_sample),
        q=correlation.q,
        detection_threshold=detection_threshold(n_assets, n_obs),
    )
