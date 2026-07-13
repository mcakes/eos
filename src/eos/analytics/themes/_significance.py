"""Noise gates. Every claim this layer makes passes through one of these.

A system whose job is to surface interesting things will surface interesting
things about nothing. Rolling-window wiggle is indistinguishable from a regime
shift unless it is gated, and with K themes over N names the name-to-theme channel
alone runs hundreds of tests per evaluation — at a naive 5% level that is dozens
of guaranteed false findings every month. Hence: two-sample tests between
non-overlapping windows, and Benjamini-Hochberg across each family.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.stats import norm


@dataclass(frozen=True)
class TwoSampleTest:
    """A difference between two independent windows, with its own noise level."""

    delta: float
    standard_error: float
    z: float
    p_value: float

    @property
    def is_significant(self) -> bool:
        """At the raw 5% level. Prefer the BH-adjusted verdict for any family."""
        return bool(self.p_value < 0.05)


def _two_sided(delta: float, standard_error: float) -> TwoSampleTest:
    if standard_error <= 0 or not np.isfinite(standard_error):
        return TwoSampleTest(delta, standard_error, float("nan"), float("nan"))
    z = delta / standard_error
    p = float(2.0 * norm.sf(abs(z)))
    return TwoSampleTest(delta=delta, standard_error=standard_error, z=float(z), p_value=p)


def fisher_z_test(rho_a: float, n_a: int, rho_b: float, n_b: int) -> TwoSampleTest:
    """Test that two correlations, from two *independent* samples, differ.

    `arctanh` is variance-stabilising: z = arctanh(rho) is approximately normal
    with variance 1/(n - 3) regardless of the true rho, which is what makes a
    difference of correlations testable at all.

    The independence assumption is load-bearing and is why this layer insists on
    *non-overlapping* windows. Adjacent rolling windows share nearly all their
    data; their sampling errors are almost perfectly correlated, the variance
    below is then badly wrong, and every wiggle looks like news.
    """
    if n_a < 4 or n_b < 4:
        raise ValueError(f"Fisher z needs at least 4 observations per window, got {n_a}, {n_b}")

    clipped_a = float(np.clip(rho_a, -0.999999, 0.999999))
    clipped_b = float(np.clip(rho_b, -0.999999, 0.999999))
    delta = float(np.arctanh(clipped_a) - np.arctanh(clipped_b))
    standard_error = float(np.sqrt(1.0 / (n_a - 3) + 1.0 / (n_b - 3)))
    return _two_sided(delta, standard_error)


def beta_delta_test(beta_a: float, se_a: float, beta_b: float, se_b: float) -> TwoSampleTest:
    """Test that a loading estimated on window A differs from one on window B.

    The windows must not overlap: the variances add in quadrature only because
    the two estimates are independent.
    """
    return _two_sided(float(beta_a - beta_b), float(np.sqrt(se_a**2 + se_b**2)))


def benjamini_hochberg(p_values: np.ndarray, q: float = 0.10) -> tuple[np.ndarray, np.ndarray]:
    """Control the false discovery rate across a family of tests.

    Returns `(rejected, adjusted)`. NaN p-values are never rejected and never
    count towards the family size — a test that could not be computed is not a
    test that passed.

    Why FDR and not Bonferroni: with ~500 name-to-theme tests per evaluation,
    Bonferroni would demand p < 1e-4 and the system would report nothing, ever.
    FDR accepts that a stated fraction of findings are false and keeps the rest
    discoverable, which is the right trade for a research tool.
    """
    p = np.asarray(p_values, dtype=float)
    rejected = np.zeros(p.shape, dtype=bool)
    adjusted = np.full(p.shape, np.nan)

    usable = np.flatnonzero(np.isfinite(p))
    m = usable.size
    if m == 0:
        return rejected, adjusted

    order = usable[np.argsort(p[usable], kind="stable")]
    ranked = p[order]
    ranks = np.arange(1, m + 1)

    # Monotone step-up: adjusted_(i) = min over j >= i of (m/j) * p_(j), capped at 1.
    scaled = ranked * m / ranks
    monotone = np.minimum.accumulate(scaled[::-1])[::-1]
    adjusted[order] = np.minimum(monotone, 1.0)

    below = np.flatnonzero(ranked <= ranks * q / m)
    if below.size:
        rejected[order[: below[-1] + 1]] = True

    return rejected, adjusted


def subspace_angle_degrees(u: np.ndarray, v: np.ndarray) -> float:
    """Angle between two *lines* (not vectors), in degrees, in [0, 90].

    Absolute value of the inner product, because an eigenvector's sign is gauge:
    a flipped loading vector is the same theme, not a 180-degree rotation of it.
    """
    u_hat = np.asarray(u, dtype=float).ravel()
    v_hat = np.asarray(v, dtype=float).ravel()
    if u_hat.shape != v_hat.shape:
        raise ValueError(f"vectors must match: {u_hat.shape} vs {v_hat.shape}")

    norms = np.linalg.norm(u_hat) * np.linalg.norm(v_hat)
    if norms == 0:
        raise ValueError("cannot take the angle to a zero vector")

    cosine = float(np.clip(abs(u_hat @ v_hat) / norms, 0.0, 1.0))
    return float(np.degrees(np.arccos(cosine)))


def _pc1(window: np.ndarray) -> np.ndarray:
    centred = window - window.mean(axis=0)
    _, _, vt = np.linalg.svd(centred, full_matrices=False)
    return np.asarray(vt[0], dtype=float)


def bootstrap_angle_ci(
    window: np.ndarray,
    frozen: np.ndarray,
    *,
    block: int = 21,
    n_boot: int = 200,
    alpha: float = 0.05,
    seed: int = 0,
) -> tuple[float, float]:
    """Percentile CI for the angle between a window's PC1 and a frozen vector.

    A *circular block* bootstrap: resampling individual days would destroy the
    serial dependence in the panel and give a CI that is far too tight, so we
    resample contiguous blocks of `block` days (default one trading month).

    The lower bound is the number that matters. It answers the only question
    worth asking: is this theme's rotation away from its anchor larger than what
    resampling alone would produce?
    """
    rows, _ = window.shape
    if rows < block:
        raise ValueError(f"window of {rows} rows is shorter than the block length {block}")

    rng = np.random.default_rng(seed)
    n_blocks = int(np.ceil(rows / block))

    angles = np.empty(n_boot)
    for i in range(n_boot):
        starts = rng.integers(0, rows, size=n_blocks)
        index = np.concatenate([(np.arange(s, s + block) % rows) for s in starts])[:rows]
        angles[i] = subspace_angle_degrees(_pc1(window[index]), frozen)

    low, high = np.quantile(angles, [alpha / 2.0, 1.0 - alpha / 2.0])
    return float(low), float(high)
