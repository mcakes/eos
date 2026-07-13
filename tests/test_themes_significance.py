from __future__ import annotations

import numpy as np
import pytest

from eos.analytics.themes._significance import (
    _pc1,
    benjamini_hochberg,
    beta_delta_test,
    bootstrap_angle_ci,
    fisher_z_test,
    subspace_angle_degrees,
)


def test_fisher_z_identical_correlations_give_zero_delta_and_p_one() -> None:
    result = fisher_z_test(0.5, 126, 0.5, 126)
    assert result.delta == pytest.approx(0.0)
    assert result.p_value == pytest.approx(1.0)


def test_fisher_z_standard_error_matches_the_closed_form() -> None:
    """se = sqrt(1/(n_a - 3) + 1/(n_b - 3)), computed here independently."""
    result = fisher_z_test(0.6, 126, 0.2, 100)
    expected_se = np.sqrt(1.0 / (126 - 3) + 1.0 / (100 - 3))
    assert result.standard_error == pytest.approx(expected_se)
    expected_delta = np.arctanh(0.6) - np.arctanh(0.2)
    assert result.delta == pytest.approx(expected_delta)


def test_fisher_z_detects_a_large_correlation_change() -> None:
    result = fisher_z_test(0.8, 126, 0.1, 126)
    assert result.p_value < 1e-6


def test_fisher_z_calibration_under_the_null() -> None:
    """THE test with teeth: on data where nothing changed, reject ~5% of the time.

    Two independent samples from the SAME bivariate normal. Any honest test must
    reject at close to its nominal rate; a test that rejects far more is
    manufacturing findings, which is precisely the failure mode this whole layer
    exists to prevent.
    """
    rng = np.random.default_rng(0)
    n, trials, rho = 126, 2000, 0.4
    cov = np.array([[1.0, rho], [rho, 1.0]])

    rejections = 0
    for _ in range(trials):
        a = rng.multivariate_normal([0.0, 0.0], cov, size=n)
        b = rng.multivariate_normal([0.0, 0.0], cov, size=n)
        result = fisher_z_test(float(np.corrcoef(a.T)[0, 1]), n, float(np.corrcoef(b.T)[0, 1]), n)
        rejections += result.p_value < 0.05

    rate = rejections / trials
    assert 0.03 < rate < 0.07, f"nominal 5% test rejected {rate:.1%} of the time"


def test_fisher_z_rejects_degenerate_sample_sizes() -> None:
    with pytest.raises(ValueError, match="at least 4"):
        fisher_z_test(0.5, 3, 0.5, 126)


def test_beta_delta_standard_error_adds_in_quadrature() -> None:
    result = beta_delta_test(0.8, 0.1, 0.3, 0.2)
    assert result.delta == pytest.approx(0.5)
    assert result.standard_error == pytest.approx(np.sqrt(0.1**2 + 0.2**2))
    assert result.z == pytest.approx(0.5 / np.sqrt(0.05))


def test_beta_delta_zero_standard_error_is_not_infinitely_significant() -> None:
    """A degenerate SE must not produce a p-value of 0."""
    result = beta_delta_test(0.5, 0.0, 0.5, 0.0)
    assert np.isnan(result.p_value)


def test_benjamini_hochberg_rejects_nothing_when_all_p_are_uniform() -> None:
    rng = np.random.default_rng(1)
    p = rng.uniform(size=500)
    rejected, _ = benjamini_hochberg(p, q=0.10)
    assert rejected.sum() <= 5, f"BH rejected {rejected.sum()} of 500 pure-null tests"


def test_benjamini_hochberg_finds_planted_signal() -> None:
    p = np.concatenate([np.full(10, 1e-8), np.linspace(0.2, 0.99, 490)])
    rejected, _ = benjamini_hochberg(p, q=0.10)
    assert rejected[:10].all()
    assert not rejected[10:].any()


def test_benjamini_hochberg_rejects_the_full_stepup_prefix_not_just_survivors() -> None:
    """Step-up, not pointwise: BH rejects everything up to the LAST rank that
    clears its threshold, not merely the ranks that individually clear it.

    A common bug implements the pointwise mask `p_(k) <= k*q/m` and stops
    there, which under-rejects whenever that mask has a gap — a rank that
    fails its own threshold but sits below a later rank that passes. This
    fixture is built by hand (m=20, q=0.10) so that rank 2 is exactly such a
    gap: it fails `p_(2) <= 2*0.10/20 = 0.01` (p_(2) = 0.012), but rank 3
    passes `p_(3) <= 3*0.10/20 = 0.015` (p_(3) = 0.014), so correct step-up BH
    must reject ranks 1-3 as a block. A pointwise implementation rejects only
    ranks 1 and 3, silently dropping rank 2 — verified against a local
    pointwise variant before this assertion was written.
    """
    p = np.array([0.001, 0.012, 0.014, *np.linspace(0.5, 0.99, 17)])
    rejected, _ = benjamini_hochberg(p, q=0.10)
    expected = np.array([True, True, True, *([False] * 17)])
    np.testing.assert_array_equal(rejected, expected)


def test_benjamini_hochberg_adjusted_values_are_monotone_and_bounded() -> None:
    rng = np.random.default_rng(2)
    p = np.sort(rng.uniform(size=100))
    _, adjusted = benjamini_hochberg(p, q=0.10)
    assert np.all(np.diff(adjusted) >= -1e-12), "adjusted p-values must be monotone"
    assert np.all(adjusted <= 1.0)
    assert np.all(adjusted >= p - 1e-12), "adjustment can only increase a p-value"


def test_benjamini_hochberg_handles_nan_by_never_rejecting() -> None:
    p = np.array([1e-9, np.nan, 0.5])
    rejected, adjusted = benjamini_hochberg(p, q=0.10)
    assert rejected[0]
    assert not rejected[1]
    assert np.isnan(adjusted[1])


def test_subspace_angle_is_sign_invariant() -> None:
    """Eigenvector sign is gauge. A flipped vector is the SAME theme, angle 0."""
    u = np.array([0.6, 0.8])
    assert subspace_angle_degrees(u, u) == pytest.approx(0.0, abs=1e-8)
    assert subspace_angle_degrees(u, -u) == pytest.approx(0.0, abs=1e-8)


def test_subspace_angle_orthogonal_is_ninety_degrees() -> None:
    assert subspace_angle_degrees(np.array([1.0, 0.0]), np.array([0.0, 1.0])) == pytest.approx(90.0)


def test_bootstrap_angle_ci_covers_zero_for_a_stable_block() -> None:
    """A block whose PC1 is genuinely the frozen vector must not be flagged."""
    rng = np.random.default_rng(3)
    n_obs, n_names = 500, 6
    frozen = np.ones(n_names) / np.sqrt(n_names)
    factor = rng.normal(size=n_obs)
    window = np.outer(factor, frozen) * 3.0 + rng.normal(size=(n_obs, n_names))

    low, high = bootstrap_angle_ci(window, frozen, n_boot=200, seed=0)
    assert low < 15.0, f"stable block flagged as drifting: CI ({low:.1f}, {high:.1f})"


def test_bootstrap_angle_ci_excludes_zero_for_a_rotated_block() -> None:
    """A block whose PC1 has genuinely rotated away must be flagged."""
    rng = np.random.default_rng(4)
    n_obs, n_names = 500, 6
    frozen = np.ones(n_names) / np.sqrt(n_names)
    rotated = np.array([3.0, 3.0, 1.0, 1.0, -1.0, -1.0])
    rotated = rotated / np.linalg.norm(rotated)
    factor = rng.normal(size=n_obs)
    window = np.outer(factor, rotated) * 3.0 + rng.normal(size=(n_obs, n_names)) * 0.5

    low, _ = bootstrap_angle_ci(window, frozen, n_boot=200, seed=0)
    assert low > 15.0, f"rotated block not flagged: lower bound {low:.1f} degrees"


def _iid_row_bootstrap_angle_ci(
    window: np.ndarray,
    frozen: np.ndarray,
    *,
    n_boot: int = 500,
    alpha: float = 0.05,
    seed: int = 0,
) -> tuple[float, float]:
    """The known-wrong baseline: resamples individual rows instead of blocks.

    Reference implementation for `test_bootstrap_angle_ci_is_wider_than_iid...`
    below, NOT a test of the module. It exists to give that test a concrete
    "too tight" CI to compare against, mirroring exactly the bug
    `bootstrap_angle_ci`'s block resampling is meant to prevent.
    """
    rows, _ = window.shape
    rng = np.random.default_rng(seed)
    angles = np.empty(n_boot)
    for i in range(n_boot):
        idx = rng.integers(0, rows, size=rows)
        angles[i] = subspace_angle_degrees(_pc1(window[idx]), frozen)
    low, high = np.quantile(angles, [alpha / 2.0, 1.0 - alpha / 2.0])
    return float(low), float(high)


def test_bootstrap_angle_ci_is_wider_than_iid_resampling_under_serial_dependence() -> None:
    """The whole reason this is a *block* bootstrap and not a row bootstrap.

    Both existing bootstrap tests above build `window` from independent daily
    draws, which have no serial dependence for a block bootstrap to protect
    against — an i.i.d.-row bootstrap passes them unchanged. Here the driving
    factor is a strongly persistent AR(1) (phi=0.98), so the effective sample
    size is far below the row count: a day tells you almost nothing that its
    neighbours didn't already. A correct circular-block bootstrap preserves
    that dependence and must produce a materially wider CI than resampling
    individual rows, which treats every day as fresh information. If the
    module's block resampling were silently swapped for row resampling, the
    two CIs would coincide and this assertion would fail (checked directly:
    see task-2-report.md).
    """
    rng = np.random.default_rng(1)
    n_obs, n_names, phi = 1000, 6, 0.98
    frozen = np.ones(n_names) / np.sqrt(n_names)

    innovations = rng.normal(size=n_obs)
    factor = np.empty(n_obs)
    factor[0] = innovations[0]
    for t in range(1, n_obs):
        factor[t] = phi * factor[t - 1] + np.sqrt(1 - phi**2) * innovations[t]
    window = np.outer(factor, frozen) * 1.0 + rng.normal(size=(n_obs, n_names)) * 1.5

    low_block, high_block = bootstrap_angle_ci(window, frozen, n_boot=500, seed=0)
    low_iid, high_iid = _iid_row_bootstrap_angle_ci(window, frozen, n_boot=500, seed=0)

    width_block = high_block - low_block
    width_iid = high_iid - low_iid
    assert width_block > 1.15 * width_iid, (
        f"block CI ({width_block:.1f} degrees) is not materially wider than "
        f"the i.i.d.-row CI ({width_iid:.1f} degrees) under strong serial "
        "dependence; block resampling is not doing its job"
    )
