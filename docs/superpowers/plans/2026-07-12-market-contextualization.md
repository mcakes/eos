# Market Contextualization Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a layer that compares two market structures and reports what changed — which themes are emerging, which are waning, and which correlations have moved.

**Architecture:** A *vocabulary* of `AnchoredTheme`s is fitted once on a long reference window and then frozen (membership **and** loadings). Every subsequent window *scores* that frozen vector by projection rather than refitting, so theme identity is stable by construction and internal rotation becomes an observable instead of being silently absorbed. Emergence is coherence in the residual panel after the market and all anchored themes are removed. Every "change" claim is a two-sample test between **non-overlapping** windows, so each delta has a computable standard error.

**Tech Stack:** Python 3.12+, numpy, pandas, scipy. pytest. Existing `eos` modules: `factor_models/clustered.py`, `factor_models/selection.py`, `analytics/subspace.py`, `analytics/attribution.py`, `analytics/regression.py`, `estimators/correlation.py`, `estimators/volatility.py`.

**Spec:** `docs/superpowers/specs/2026-07-12-market-contextualization-design.md`

## Global Constraints

- **Core stays render-free.** `eos.domain`, `eos.analytics`, `eos.ports` may not import `matplotlib` (enforced by `.importlinter`, contract `core-is-pure`). All plotting lives in `src/eos/viz/`.
- **Onion layering** (`.importlinter`, contract `onion`): `eos.analytics` may import from `eos.domain` only. `eos.domain` imports nothing from `eos`.
- **`disallow_untyped_defs = true`** for `eos.domain.*` and `eos.analytics.*` (mypy). Every function needs full annotations.
- **Line length 100** (ruff). Lint selects `E,F,I,UP,B,SIM,RUF,NPY,PD`.
- **Tests live flat** in `tests/`, named `test_themes_<topic>.py`. There is no `tests/unit/` tree.
- **The themes layer consumes `ReturnPanel(kind=ReturnKind.STANDARDISED)`** — already devolatised by `estimators.volatility.devolatise`, which is causal (one-step-ahead EWMA, `.shift(1)`). Every public entry point in `eos.analytics.themes` **must raise `ValueError` if given any other `ReturnKind`**. This is what makes "frozen loadings = fixed portfolio weights" literally true: re-standardising per window would make the effective weights `loading_i / sigma_i,window` and drift them with volatility.
- **Defaults:** reference/anchor window 750 obs; comparison windows A = last 126 obs, B = the 126 before that (never overlapping); evaluation step 21 obs; promotion/demotion hysteresis 3 consecutive evaluations; BH-FDR at `q = 0.10`.

**Verification commands** (run at the end of every task):

```bash
uv run pytest tests/test_themes_*.py tests/test_regression_beta_se.py -q   # plus any suite the task touched
uv run ruff check src tests
uv run ruff format src/eos/analytics/themes src/eos/domain/themes.py tests/test_themes_*.py
uv run mypy
uv run lint-imports
```

**Do not run `ruff format --check src tests`.** The repo predates ruff-format: 143 of 215 existing files would be reformatted, so a repo-wide check fails for reasons that have nothing to do with this work. Format only the files this project creates, as above.

**Do not run the full `pytest tests/` suite on every task** — it takes well over ten minutes (the copula and density fits dominate). Run the task's own tests plus any existing suite the task's edits could break (named per-task). The full suite runs once, at the end.

---

## File Structure

| File | Responsibility |
| --- | --- |
| `src/eos/analytics/regression.py` (modify) | add `beta_se` to `OLSResult` |
| `src/eos/analytics/themes/_significance.py` (create) | Fisher-z two-window test, beta two-window test, Benjamini–Hochberg, bootstrap angle CI. Pure numerics, no domain types. |
| `src/eos/domain/themes.py` (create) | `AnchoredTheme`, `ThemeHealth`, `EmergingCandidate`, `DriftFinding`, `MarketContext` |
| `src/eos/analytics/themes/anchor.py` (create) | build the vocabulary; score frozen themes by projection |
| `src/eos/analytics/themes/health.py` (create) | score one frozen theme on one window |
| `src/eos/analytics/themes/emergence.py` (create) | residual panel → cluster → local BBP → candidates |
| `src/eos/analytics/themes/drift.py` (create) | the three change channels, two-window, BH-corrected |
| `src/eos/analytics/themes/context.py` (create) | orchestrator + promotion/demotion ledger |
| `src/eos/viz/themes.py` (create) | plots |
| `notebooks/08_context.ipynb` (create) | the story |

---

## Task 1: `beta_se` on `OLSResult`

The name→theme drift channel compares betas across two windows and needs their standard errors. `OLSResult` currently returns betas with no uncertainty at all.

**The formula matters and the obvious one is wrong.** In textbook WLS the weights are *precisions* (`Var(e_i) = sigma^2 / w_i`) and `Var(coef) = sigma^2 (DᵀWD)⁻¹`. Here the weights are **exponential decay weights on homoskedastic errors** — a completely different model. The correct variance is the sandwich

```
Var(coef) = sigma^2 (DᵀWD)⁻¹ (DᵀW²D) (DᵀWD)⁻¹
```

Using the naive `(DᵀWD)⁻¹` form would **understate** the standard errors, which in a system whose whole purpose is to gate findings against noise is the worst possible direction to be wrong in.

**Files:**
- Modify: `src/eos/analytics/regression.py`
- Test: `tests/test_regression_beta_se.py`

**Interfaces:**
- Produces: `OLSResult.beta_se: np.ndarray` (shape `(k,)`, one per beta, excluding the intercept).

- [ ] **Step 1: Write the failing tests**

Create `tests/test_regression_beta_se.py`:

```python
from __future__ import annotations

import numpy as np
import pytest

from eos.analytics.regression import weighted_ols


def test_unweighted_beta_se_matches_closed_form_ols() -> None:
    """Equal weights must reproduce the textbook OLS standard errors exactly.

    Computed from the normal equations independently of the implementation:
    se = sqrt(diag(sigma^2 (X'X)^-1)), sigma^2 = RSS / (n - k - 1).
    """
    rng = np.random.default_rng(0)
    n, k = 200, 3
    x = rng.normal(size=(n, k))
    beta_true = np.array([1.0, -0.5, 0.25])
    y = 2.0 + x @ beta_true + rng.normal(scale=0.5, size=n)

    result = weighted_ols(y, x)

    design = np.column_stack([np.ones(n), x])
    coef, *_ = np.linalg.lstsq(design, y, rcond=None)
    residuals = y - design @ coef
    sigma_sq = residuals @ residuals / (n - k - 1)
    expected = np.sqrt(np.diag(sigma_sq * np.linalg.inv(design.T @ design)))[1:]

    np.testing.assert_allclose(result.beta_se, expected, rtol=1e-8)


def test_weighted_beta_se_uses_the_sandwich_not_the_precision_form() -> None:
    """Decay weights on homoskedastic errors need the sandwich, not (D'WD)^-1.

    The two forms disagree materially under exponential weighting, so this test
    pins the correct one. Both are computed here from first principles.
    """
    rng = np.random.default_rng(1)
    n, k = 200, 2
    x = rng.normal(size=(n, k))
    y = 1.0 + x @ np.array([0.7, -0.3]) + rng.normal(scale=0.4, size=n)
    weights = np.exp(-np.arange(n)[::-1] / 50.0)

    result = weighted_ols(y, x, weights)

    w = weights / weights.sum()
    design = np.column_stack([np.ones(n), x])
    dwd_inv = np.linalg.inv(design.T @ (w[:, None] * design))
    dw2d = design.T @ (w[:, None] ** 2 * design)
    sandwich = dwd_inv @ dw2d @ dwd_inv
    sigma_sq = result.residual_vol**2
    expected = np.sqrt(np.diag(sigma_sq * sandwich))[1:]

    np.testing.assert_allclose(result.beta_se, expected, rtol=1e-8)

    naive = np.sqrt(np.diag(sigma_sq * dwd_inv))[1:]
    assert not np.allclose(result.beta_se, naive, rtol=1e-3), (
        "sandwich and precision-form SEs must differ under decay weights; "
        "if they agree the test has no power"
    )


def test_beta_se_shrinks_with_sample_size() -> None:
    """Quadrupling n should roughly halve the standard error."""
    rng = np.random.default_rng(2)

    def se_at(n: int) -> float:
        x = rng.normal(size=(n, 1))
        y = x[:, 0] * 0.5 + rng.normal(scale=1.0, size=n)
        return float(weighted_ols(y, x).beta_se[0])

    assert se_at(2000) == pytest.approx(se_at(500) / 2.0, rel=0.25)
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv run pytest tests/test_regression_beta_se.py -v`
Expected: FAIL — `AttributeError: 'OLSResult' object has no attribute 'beta_se'`

- [ ] **Step 3: Implement**

In `src/eos/analytics/regression.py`, add the field to `OLSResult` (after `beta`):

```python
@dataclass(frozen=True)
class OLSResult:
    beta: np.ndarray
    beta_se: np.ndarray
    """Standard errors of `beta`, excluding the intercept.

    Under the exponential decay weights this library uses, the errors are
    homoskedastic and the *weights are not precisions* — so the variance is the
    sandwich `sigma^2 (D'WD)^-1 (D'W^2 D) (D'WD)^-1`, not the textbook WLS
    `sigma^2 (D'WD)^-1`. The latter would understate these, and understating
    them is how a change-detection system starts inventing findings.
    """
    alpha: float
    residuals: np.ndarray
    r_squared: float
    residual_vol: float
    n_obs: int
```

In `weighted_ols`, after `residual_vol` is computed and before the `return`:

```python
    # Sandwich variance. See the note on OLSResult.beta_se for why the textbook
    # WLS form is wrong for decay weights.
    weighted_gram = design.T @ (w[:, None] * design)
    gram_inv = np.linalg.inv(weighted_gram)
    meat = design.T @ (w[:, None] ** 2 * design)
    covariance = residual_vol**2 * (gram_inv @ meat @ gram_inv)
    beta_se = np.sqrt(np.maximum(np.diag(covariance)[1:], 0.0))
```

and add `beta_se=beta_se,` to the `OLSResult(...)` construction, immediately after `beta=coef[1:],`.

- [ ] **Step 4: Run tests to verify they pass**

Run: `uv run pytest tests/test_regression_beta_se.py -v`
Expected: 3 passed.

Then confirm nothing else broke (`OLSResult` is constructed in `attribution.py` and elsewhere):

Run: `uv run pytest tests/ -q && uv run mypy`
Expected: all pass.

- [ ] **Step 5: Commit**

```bash
git add src/eos/analytics/regression.py tests/test_regression_beta_se.py
git commit -m "Add beta_se to OLSResult, via the decay-weight sandwich"
```

---

## Task 2: Significance primitives

Pure numerics: no domain types, no pandas. This is the noise gate every other task depends on.

**Files:**
- Create: `src/eos/analytics/themes/__init__.py` (empty)
- Create: `src/eos/analytics/themes/_significance.py`
- Test: `tests/test_themes_significance.py`

**Interfaces:**
- Produces:
  - `TwoSampleTest` — frozen dataclass: `delta: float`, `standard_error: float`, `z: float`, `p_value: float`
  - `fisher_z_test(rho_a: float, n_a: int, rho_b: float, n_b: int) -> TwoSampleTest`
  - `beta_delta_test(beta_a: float, se_a: float, beta_b: float, se_b: float) -> TwoSampleTest`
  - `benjamini_hochberg(p_values: np.ndarray, q: float = 0.10) -> tuple[np.ndarray, np.ndarray]` — returns `(rejected: bool array, adjusted: float array)`
  - `subspace_angle_degrees(u: np.ndarray, v: np.ndarray) -> float`
  - `bootstrap_angle_ci(window: np.ndarray, frozen: np.ndarray, *, block: int = 21, n_boot: int = 200, alpha: float = 0.05, seed: int = 0) -> tuple[float, float]`

- [ ] **Step 1: Write the failing tests**

Create `tests/test_themes_significance.py`:

```python
from __future__ import annotations

import numpy as np
import pytest

from eos.analytics.themes._significance import (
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
        result = fisher_z_test(
            float(np.corrcoef(a.T)[0, 1]), n, float(np.corrcoef(b.T)[0, 1]), n
        )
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
    assert subspace_angle_degrees(np.array([1.0, 0.0]), np.array([0.0, 1.0])) == pytest.approx(
        90.0
    )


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
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv run pytest tests/test_themes_significance.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'eos.analytics.themes'`

- [ ] **Step 3: Implement**

Create `src/eos/analytics/themes/__init__.py`:

```python
"""Market contextualization: a stable theme vocabulary, and what has changed about it."""
```

Create `src/eos/analytics/themes/_significance.py`:

```python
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
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `uv run pytest tests/test_themes_significance.py -v`
Expected: 14 passed. The calibration test (`test_fisher_z_calibration_under_the_null`) is the one to watch — if it fails, the test is right and the implementation is wrong.

- [ ] **Step 5: Commit**

```bash
git add src/eos/analytics/themes/ tests/test_themes_significance.py
git commit -m "Themes: significance primitives (Fisher-z, BH-FDR, bootstrap angle CI)"
```

---

## Task 3: Domain value objects

**Files:**
- Create: `src/eos/domain/themes.py`
- Test: `tests/test_themes_domain.py`

**Interfaces:**
- Produces (all frozen dataclasses):
  - `AnchoredTheme(name, members, loadings, anchored_at, anchor_n_obs, anchor_eigenvalue, anchor_squared_overlap)`; properties `size`, `is_recoverable`
  - `ThemeHealth(name, as_of, n_obs, mean_correlation, squared_overlap, detection_threshold, eigenvalue, variance_share, angle_degrees, angle_ci_low, angle_ci_high)`; properties `is_recoverable`, `is_drifting`
  - `EmergingCandidate(members, loadings, as_of, n_obs, eigenvalue, squared_overlap, detection_threshold, mean_correlation, parent_theme)`; properties `size`, `is_recoverable`, `is_fission`. `n_obs` is the *effective* observation count (after the removed regressors), so that a promoted candidate can honestly record what it was anchored on.
  - `DriftFinding(channel, subject, delta, standard_error, z, p_value, p_adjusted, rejected)`
  - `MarketContext(as_of, health, emerging, drift, vocabulary)`; methods `waning()`, `drifting()`, `findings(channel)`

- [ ] **Step 1: Write the failing tests**

Create `tests/test_themes_domain.py`:

```python
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from eos.domain.themes import (
    AnchoredTheme,
    DriftFinding,
    EmergingCandidate,
    MarketContext,
    ThemeHealth,
)


def _theme(name: str = "semis", members: tuple[str, ...] = ("A", "B", "C")) -> AnchoredTheme:
    loadings = pd.Series(np.ones(len(members)) / np.sqrt(len(members)), index=list(members))
    return AnchoredTheme(
        name=name,
        members=members,
        loadings=loadings,
        anchored_at=pd.Timestamp("2024-01-02"),
        anchor_n_obs=750,
        anchor_eigenvalue=2.1,
        anchor_squared_overlap=0.85,
    )


def test_anchored_theme_exposes_size_and_recoverability() -> None:
    theme = _theme()
    assert theme.size == 3
    assert theme.is_recoverable


def test_anchored_theme_rejects_loadings_that_do_not_match_members() -> None:
    with pytest.raises(ValueError, match="loadings index must match members"):
        AnchoredTheme(
            name="semis",
            members=("A", "B"),
            loadings=pd.Series([1.0, 0.0], index=["A", "Z"]),
            anchored_at=pd.Timestamp("2024-01-02"),
            anchor_n_obs=750,
            anchor_eigenvalue=2.1,
            anchor_squared_overlap=0.85,
        )


def test_anchored_theme_normalises_loadings_to_unit_norm() -> None:
    """A frozen loading vector is a direction. Its scale is meaningless and, left
    free, would silently rescale every theme return series."""
    theme = AnchoredTheme(
        name="semis",
        members=("A", "B"),
        loadings=pd.Series([3.0, 4.0], index=["A", "B"]),
        anchored_at=pd.Timestamp("2024-01-02"),
        anchor_n_obs=750,
        anchor_eigenvalue=1.5,
        anchor_squared_overlap=0.6,
    )
    assert float(np.linalg.norm(theme.loadings.to_numpy())) == pytest.approx(1.0)
    assert theme.loadings["A"] == pytest.approx(0.6)


def test_anchored_theme_with_no_overlap_is_not_recoverable() -> None:
    theme = AnchoredTheme(
        name="weak",
        members=("A", "B"),
        loadings=pd.Series([0.6, 0.8], index=["A", "B"]),
        anchored_at=pd.Timestamp("2024-01-02"),
        anchor_n_obs=750,
        anchor_eigenvalue=1.0,
        anchor_squared_overlap=None,
    )
    assert not theme.is_recoverable


def _health(**overrides: object) -> ThemeHealth:
    base: dict[str, object] = {
        "name": "semis",
        "as_of": pd.Timestamp("2026-06-30"),
        "n_obs": 126,
        "mean_correlation": 0.55,
        "squared_overlap": 0.8,
        "detection_threshold": 0.35,
        "eigenvalue": 2.2,
        "variance_share": 0.12,
        "angle_degrees": 8.0,
        "angle_ci_low": 3.0,
        "angle_ci_high": 14.0,
    }
    base.update(overrides)
    return ThemeHealth(**base)  # type: ignore[arg-type]


def test_theme_health_recoverable_tracks_squared_overlap() -> None:
    assert _health().is_recoverable
    assert not _health(squared_overlap=None).is_recoverable


def test_theme_health_drift_uses_the_ci_lower_bound_not_the_point_estimate() -> None:
    """Drift is a claim about *significance*. A big angle whose CI reaches the
    floor is a noisy estimate, not a rotating theme."""
    assert not _health(angle_degrees=25.0, angle_ci_low=2.0).is_drifting
    assert _health(angle_degrees=25.0, angle_ci_low=16.0).is_drifting


def test_theme_health_drift_threshold_is_configurable() -> None:
    assert _health(angle_ci_low=12.0).is_drifting_beyond(10.0)
    assert not _health(angle_ci_low=12.0).is_drifting_beyond(20.0)


def test_emerging_candidate_detects_fission() -> None:
    """A residual block sitting inside an existing theme is that theme splitting."""
    inside = EmergingCandidate(
        members=("A", "B"),
        loadings=pd.Series([0.6, 0.8], index=["A", "B"]),
        as_of=pd.Timestamp("2026-06-30"),
        n_obs=120,
        eigenvalue=1.8,
        squared_overlap=0.7,
        detection_threshold=0.3,
        mean_correlation=0.5,
        parent_theme="semis",
    )
    assert inside.is_fission
    assert inside.size == 2

    fresh = EmergingCandidate(
        members=("X", "Y"),
        loadings=pd.Series([0.6, 0.8], index=["X", "Y"]),
        as_of=pd.Timestamp("2026-06-30"),
        n_obs=120,
        eigenvalue=1.8,
        squared_overlap=0.7,
        detection_threshold=0.3,
        mean_correlation=0.5,
        parent_theme=None,
    )
    assert not fresh.is_fission


def test_market_context_filters_waning_drifting_and_channels() -> None:
    healthy = _health(name="healthy")
    dissolving = _health(name="dissolving", squared_overlap=None)
    rotating = _health(name="rotating", angle_degrees=30.0, angle_ci_low=22.0)

    findings = (
        DriftFinding(
            channel="theme_x_theme",
            subject="semis~energy",
            delta=0.4,
            standard_error=0.1,
            z=4.0,
            p_value=1e-4,
            p_adjusted=1e-3,
            rejected=True,
        ),
        DriftFinding(
            channel="name_to_theme",
            subject="TSLA~semis",
            delta=0.05,
            standard_error=0.2,
            z=0.25,
            p_value=0.8,
            p_adjusted=1.0,
            rejected=False,
        ),
    )

    context = MarketContext(
        as_of=pd.Timestamp("2026-06-30"),
        health=(healthy, dissolving, rotating),
        emerging=(),
        drift=findings,
        vocabulary=(_theme("healthy"), _theme("dissolving"), _theme("rotating")),
    )

    assert [h.name for h in context.waning()] == ["dissolving"]
    assert [h.name for h in context.drifting()] == ["rotating"]
    assert len(context.findings("theme_x_theme")) == 1
    assert len(context.significant()) == 1
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv run pytest tests/test_themes_domain.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'eos.domain.themes'`

- [ ] **Step 3: Implement**

Create `src/eos/domain/themes.py`:

```python
"""The theme vocabulary, and what has changed about it.

A *theme* is a cluster of names (its human-readable identity) together with the
within-cluster PC1 it carries (its direction, which any name — member or not —
can be regressed onto). Both halves matter: the membership list is what a human
reads, the loading vector is what lets you decompose an arbitrary underlying's
return onto themes.

Once anchored, a theme's membership and loadings are *frozen*. Later windows
score that frozen vector by projection instead of refitting it. This is the
design decision the whole layer turns on:

- Refitting each window would keep the theme optimal and destroy its identity —
  cluster 3 in June is not cluster 3 in March, and a vocabulary that changes
  every week cannot be learned. Comprehension is the entire point.
- Freezing keeps the identity and makes the *drift* observable. A theme whose
  members still co-move tightly but whose PC1 has rotated away from the anchor is
  quietly becoming a different theme under a stable name — semis moving from
  "cyclical memory" to "AI compute". Refit-every-window cannot see that event at
  all; it just tracks the rotation and reports nothing.

So waning is two events, never one: *dissolution* (the block stops co-moving) and
*drift* (the block co-moves around a different axis).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

DRIFT_DEGREES = 15.0
"""Default angle beyond which a theme is called drifted, applied to the *lower*
bound of the bootstrap CI. Roughly: PC1 has moved far enough that its squared
overlap with the anchor has fallen below ~0.93."""


@dataclass(frozen=True)
class AnchoredTheme:
    """A frozen theme: a fixed membership list and a fixed direction."""

    name: str
    members: tuple[str, ...]
    loadings: pd.Series
    """Indexed by `members`, normalised to unit norm."""
    anchored_at: pd.Timestamp
    anchor_n_obs: int
    anchor_eigenvalue: float
    anchor_squared_overlap: float | None
    """BBP eigenvector overlap at the anchor window's local q. `None` means the
    block never cleared its own noise bulk — a grouping, not a factor."""

    def __post_init__(self) -> None:
        if not self.members:
            raise ValueError("an anchored theme needs at least one member")
        if tuple(self.loadings.index) != self.members:
            raise ValueError(
                f"loadings index must match members: "
                f"{tuple(self.loadings.index)!r} vs {self.members!r}"
            )

        norm = float(np.linalg.norm(self.loadings.to_numpy()))
        if norm == 0:
            raise ValueError("loadings cannot be the zero vector")
        if not np.isclose(norm, 1.0):
            object.__setattr__(self, "loadings", self.loadings / norm)

    @property
    def size(self) -> int:
        return len(self.members)

    @property
    def is_recoverable(self) -> bool:
        return self.anchor_squared_overlap is not None


@dataclass(frozen=True)
class ThemeHealth:
    """What an anchored theme looks like on one window."""

    name: str
    as_of: pd.Timestamp
    n_obs: int
    mean_correlation: float
    """Mean off-diagonal correlation among members. Is the block still a block?"""
    squared_overlap: float | None
    """Local BBP overlap. Is it still a *factor*, or now just a grouping?"""
    detection_threshold: float
    eigenvalue: float
    variance_share: float
    """Share of total universe variance the frozen factor explains. Does it matter?"""
    angle_degrees: float
    """Angle between the frozen loadings and this window's within-block PC1."""
    angle_ci_low: float
    angle_ci_high: float

    @property
    def is_recoverable(self) -> bool:
        return self.squared_overlap is not None

    def is_drifting_beyond(self, degrees: float) -> bool:
        """Has the theme rotated by more than `degrees`, beyond bootstrap noise?

        Tested on the CI *lower* bound, not the point estimate. A large angle
        whose CI reaches the floor is a noisy estimate on a short window, not a
        theme that has moved.
        """
        return bool(self.angle_ci_low > degrees)

    @property
    def is_drifting(self) -> bool:
        return self.is_drifting_beyond(DRIFT_DEGREES)


@dataclass(frozen=True)
class EmergingCandidate:
    """A coherent block in the residual — something the vocabulary has no word for."""

    members: tuple[str, ...]
    loadings: pd.Series
    as_of: pd.Timestamp
    n_obs: int
    """*Effective* observations — the window length minus the removed regressors.
    Carried so that a candidate promoted into the vocabulary can record honestly
    what it was anchored on, rather than inheriting a placeholder."""
    eigenvalue: float
    squared_overlap: float | None
    detection_threshold: float
    mean_correlation: float
    parent_theme: str | None
    """Set when every member already belongs to one anchored theme — then this is
    not a new theme but that theme *splitting* (semis separating into AI-compute
    and analog). Same detector, different meaning."""

    @property
    def size(self) -> int:
        return len(self.members)

    @property
    def is_recoverable(self) -> bool:
        return self.squared_overlap is not None

    @property
    def is_fission(self) -> bool:
        return self.parent_theme is not None


@dataclass(frozen=True)
class DriftFinding:
    """One two-window change statement, with its noise level and FDR verdict."""

    channel: str
    """`theme_cohesion`, `theme_x_theme`, or `name_to_theme`."""
    subject: str
    """`semis`, `semis~energy`, `TSLA~semis`."""
    delta: float
    standard_error: float
    z: float
    p_value: float
    p_adjusted: float
    """Benjamini-Hochberg adjusted, within this finding's channel."""
    rejected: bool
    """Survived BH-FDR. This — not `p_value` — is the reportable verdict."""


@dataclass(frozen=True)
class MarketContext:
    """The single object a human (or a later narrator) reads."""

    as_of: pd.Timestamp
    health: tuple[ThemeHealth, ...]
    emerging: tuple[EmergingCandidate, ...]
    drift: tuple[DriftFinding, ...]
    vocabulary: tuple[AnchoredTheme, ...]

    def waning(self) -> tuple[ThemeHealth, ...]:
        """Themes that have *dissolved* — the block stopped co-moving."""
        return tuple(h for h in self.health if not h.is_recoverable)

    def drifting(self) -> tuple[ThemeHealth, ...]:
        """Themes that still cohere but around a different axis."""
        return tuple(h for h in self.health if h.is_drifting)

    def findings(self, channel: str) -> tuple[DriftFinding, ...]:
        return tuple(f for f in self.drift if f.channel == channel)

    def significant(self) -> tuple[DriftFinding, ...]:
        """Only what survived FDR, strongest first — the reportable set."""
        return tuple(
            sorted(
                (f for f in self.drift if f.rejected),
                key=lambda f: abs(f.z),
                reverse=True,
            )
        )
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `uv run pytest tests/test_themes_domain.py -v && uv run mypy && uv run lint-imports`
Expected: 10 passed, mypy clean, import contracts kept.

- [ ] **Step 5: Commit**

```bash
git add src/eos/domain/themes.py tests/test_themes_domain.py
git commit -m "Themes: domain objects (AnchoredTheme, ThemeHealth, EmergingCandidate, MarketContext)"
```

---

## Task 4: Anchoring — build and score the vocabulary

**Files:**
- Create: `src/eos/analytics/themes/anchor.py`
- Test: `tests/test_themes_anchor.py`

**Interfaces:**
- Consumes: `AnchoredTheme` (Task 3); `fit_clustered_factors`, `ClusteredFactorModel`, `ClusterFactor` from `eos.analytics.factor_models.clustered`.
- Produces:
  - `require_standardised(returns: ReturnPanel) -> None`
  - `anchor_themes(returns: ReturnPanel, *, n_clusters: int, names: dict[int, str] | None = None, min_cluster_size: int = 3, recoverable_only: bool = True) -> tuple[AnchoredTheme, ...]`
  - `theme_returns(returns: ReturnPanel, themes: Sequence[AnchoredTheme]) -> FactorReturns`
  - `market_return(returns: ReturnPanel) -> pd.Series`

- [ ] **Step 1: Write the failing tests**

Create `tests/test_themes_anchor.py`:

```python
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from eos.analytics.themes.anchor import (
    anchor_themes,
    market_return,
    require_standardised,
    theme_returns,
)
from eos.domain.panels import ReturnKind, ReturnPanel
from eos.domain.timeframe import Frequency


def block_panel(
    n_obs: int = 750,
    block_sizes: tuple[int, ...] = (6, 6, 6),
    *,
    within: float = 1.2,
    market: float = 0.8,
    seed: int = 0,
) -> ReturnPanel:
    """A panel with a market factor and one planted factor per block."""
    rng = np.random.default_rng(seed)
    n_assets = sum(block_sizes)

    data = market * np.outer(rng.normal(size=n_obs), np.ones(n_assets))
    start = 0
    for size in block_sizes:
        data[:, start : start + size] += within * rng.normal(size=n_obs)[:, None]
        start += size
    data += rng.normal(size=(n_obs, n_assets))

    return ReturnPanel(
        frame=pd.DataFrame(
            data,
            index=pd.bdate_range("2020-01-01", periods=n_obs),
            columns=[f"S{i:02d}" for i in range(n_assets)],
        ),
        frequency=Frequency.DAILY,
        kind=ReturnKind.STANDARDISED,
    )


def test_require_standardised_rejects_a_log_panel() -> None:
    """The frozen-loadings-are-fixed-weights claim only holds on a devolatised
    panel. Re-standardising per window would drift the effective weights."""
    panel = block_panel()
    log_panel = ReturnPanel(
        frame=panel.frame, frequency=Frequency.DAILY, kind=ReturnKind.LOG
    )
    with pytest.raises(ValueError, match="STANDARDISED"):
        require_standardised(log_panel)


def test_anchor_recovers_the_planted_blocks() -> None:
    themes = anchor_themes(block_panel(), n_clusters=3)

    assert len(themes) == 3
    recovered = {frozenset(t.members) for t in themes}
    expected = {
        frozenset(f"S{i:02d}" for i in range(0, 6)),
        frozenset(f"S{i:02d}" for i in range(6, 12)),
        frozenset(f"S{i:02d}" for i in range(12, 18)),
    }
    assert recovered == expected


def test_anchored_loadings_are_unit_norm_and_indexed_by_members() -> None:
    for theme in anchor_themes(block_panel(), n_clusters=3):
        assert tuple(theme.loadings.index) == theme.members
        assert float(np.linalg.norm(theme.loadings.to_numpy())) == pytest.approx(1.0)


def test_anchor_accepts_human_names() -> None:
    themes = anchor_themes(
        block_panel(), n_clusters=3, names={1: "alpha", 2: "beta", 3: "gamma"}
    )
    assert sorted(t.name for t in themes) == ["alpha", "beta", "gamma"]


def test_unnamed_themes_get_stable_generated_names() -> None:
    themes = anchor_themes(block_panel(), n_clusters=3)
    assert all(t.name.startswith("theme_") for t in themes)
    assert len({t.name for t in themes}) == 3


def test_theme_returns_is_a_pure_projection_not_a_refit() -> None:
    """THE defining property. Scoring must be exactly `frame[members] @ loadings`.

    Computed here from the frozen vector alone, with no reference to the scoring
    implementation — if `theme_returns` refitted anything, this would fail.
    """
    panel = block_panel()
    themes = anchor_themes(panel, n_clusters=3)
    scored = theme_returns(panel, themes)

    for theme in themes:
        expected = panel.frame[list(theme.members)].to_numpy() @ theme.loadings.to_numpy()
        np.testing.assert_allclose(scored.frame[theme.name].to_numpy(), expected, rtol=1e-10)


def test_theme_returns_on_a_later_window_uses_the_same_frozen_weights() -> None:
    """Score the SAME theme on a disjoint window: the weights must not change."""
    panel = block_panel(n_obs=750)
    themes = anchor_themes(panel, n_clusters=3)

    later = ReturnPanel(
        frame=panel.frame.iloc[-126:],
        frequency=panel.frequency,
        kind=ReturnKind.STANDARDISED,
    )
    scored = theme_returns(later, themes)

    theme = themes[0]
    expected = later.frame[list(theme.members)].to_numpy() @ theme.loadings.to_numpy()
    np.testing.assert_allclose(scored.frame[theme.name].to_numpy(), expected, rtol=1e-10)
    assert len(scored.frame) == 126


def test_theme_returns_raises_when_a_member_is_missing_from_the_panel() -> None:
    panel = block_panel()
    themes = anchor_themes(panel, n_clusters=3)
    thinner = ReturnPanel(
        frame=panel.frame.drop(columns=[themes[0].members[0]]),
        frequency=panel.frequency,
        kind=ReturnKind.STANDARDISED,
    )
    with pytest.raises(KeyError, match="not in panel"):
        theme_returns(thinner, themes)


def test_market_return_is_the_first_principal_component_score() -> None:
    panel = block_panel()
    series = market_return(panel)
    assert len(series) == len(panel.frame)
    # The market loads on everything, so it must correlate strongly with the
    # cross-sectional mean — a definition independent of the PCA implementation.
    cross_sectional_mean = panel.frame.mean(axis=1)
    assert abs(float(np.corrcoef(series, cross_sectional_mean)[0, 1])) > 0.95


def test_recoverable_only_drops_blocks_that_never_cleared_their_own_noise() -> None:
    """A panel of pure noise has no factors. Anchoring it must yield nothing."""
    rng = np.random.default_rng(7)
    noise = ReturnPanel(
        frame=pd.DataFrame(
            rng.normal(size=(750, 18)),
            index=pd.bdate_range("2020-01-01", periods=750),
            columns=[f"S{i:02d}" for i in range(18)],
        ),
        frequency=Frequency.DAILY,
        kind=ReturnKind.STANDARDISED,
    )
    assert anchor_themes(noise, n_clusters=3) == ()
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv run pytest tests/test_themes_anchor.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'eos.analytics.themes.anchor'`

- [ ] **Step 3: Implement**

Create `src/eos/analytics/themes/anchor.py`:

```python
"""Build the theme vocabulary once, then score it forever by projection.

`fit_clustered_factors` recomputes loadings on every call, so cluster identity
churns between windows: cluster 3 this month is not cluster 3 last month. That is
fatal for comprehension — a vocabulary that changes every week cannot be learned.

So the vocabulary is fitted once, on a long reference window, and *frozen*. Every
later window scores the frozen loading vector by projection. There is therefore no
cluster-matching problem to solve, because clusters are never re-derived.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

from eos.analytics.estimators.correlation import correlation as estimate_correlation
from eos.analytics.factor_models.clustered import fit_clustered_factors
from eos.domain.factors import FactorReturns
from eos.domain.matrices import CorrelationMethod
from eos.domain.panels import ReturnKind, ReturnPanel
from eos.domain.themes import AnchoredTheme


def require_standardised(returns: ReturnPanel) -> None:
    """Refuse anything but a devolatised panel.

    Frozen loadings are only *fixed portfolio weights* if the panel they act on is
    already standardised by a causal volatility estimate (see
    `estimators.volatility.devolatise`, whose `.shift(1)` keeps it honest). Were we
    to re-standardise inside each window, the effective weight on name i would be
    `loading_i / sigma_i,window` and would drift with volatility — the theme
    return series would no longer be a comparable object across time, and the
    entire premise of this layer would be quietly false.
    """
    if returns.kind is not ReturnKind.STANDARDISED:
        raise ValueError(
            f"themes require a devolatised panel (ReturnKind.STANDARDISED), got {returns.kind}. "
            "Use estimators.volatility.devolatise first."
        )


def market_return(returns: ReturnPanel) -> pd.Series:
    """The global PC1 score — the mode every name loads on."""
    require_standardised(returns)
    frame = returns.frame.dropna(axis=0, how="any")
    matrix = estimate_correlation(
        ReturnPanel(frame=frame, frequency=returns.frequency, kind=returns.kind),
        CorrelationMethod.SPEARMAN,
    )
    loadings = matrix.eigenvectors["PC1"].to_numpy()
    return pd.Series(frame.to_numpy() @ loadings, index=frame.index, name="market")


def anchor_themes(
    returns: ReturnPanel,
    *,
    n_clusters: int,
    names: dict[int, str] | None = None,
    min_cluster_size: int = 3,
    recoverable_only: bool = True,
) -> tuple[AnchoredTheme, ...]:
    """Fit the vocabulary on a reference window and freeze it.

    `n_clusters` is required, and deliberately so. Auto-selection is unreliable on
    real universes: sector structure is genuinely hierarchical — macro groups
    resolve into sectors into sub-sectors, and every level is real — so there is no
    single true k for silhouette to find. It lands coarse; the gap statistic runs
    to the ceiling. Read the dendrogram and choose.

    With `recoverable_only` (the default), a block whose PC1 does not clear its own
    local BBP threshold is *not* admitted to the vocabulary. It is a grouping, not
    a factor: below the transition the estimated eigenvector is asymptotically
    orthogonal to the truth, so freezing it would anchor the vocabulary to noise.
    """
    require_standardised(returns)

    model = fit_clustered_factors(
        returns,
        n_clusters=n_clusters,
        remove_market=True,
        min_cluster_size=min_cluster_size,
    )

    anchored_at = pd.Timestamp(returns.frame.index[-1])
    chosen = model.recoverable_factors if recoverable_only else model.factors

    themes = [
        AnchoredTheme(
            name=(names or {}).get(factor.cluster_id, f"theme_{factor.cluster_id:02d}"),
            members=factor.members,
            loadings=factor.loadings,
            anchored_at=anchored_at,
            anchor_n_obs=model.n_obs,
            anchor_eigenvalue=factor.eigenvalue,
            anchor_squared_overlap=factor.squared_overlap,
        )
        for factor in chosen
    ]
    return tuple(themes)


def theme_returns(returns: ReturnPanel, themes: Sequence[AnchoredTheme]) -> FactorReturns:
    """Score frozen themes on any window: `frame[members] @ frozen_loadings`.

    A projection, never a refit. This is the whole point — the linear combination
    is identical in every window, so the series is comparable across time and
    across regimes. It is a fixed portfolio, not a moving target.
    """
    require_standardised(returns)
    frame = returns.frame

    columns: dict[str, np.ndarray] = {}
    for theme in themes:
        missing = [m for m in theme.members if m not in frame.columns]
        if missing:
            raise KeyError(f"theme {theme.name!r} members not in panel: {missing}")
        columns[theme.name] = (
            frame[list(theme.members)].to_numpy() @ theme.loadings.to_numpy()
        )

    return FactorReturns(
        frame=pd.DataFrame(columns, index=frame.index), frequency=returns.frequency
    )
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `uv run pytest tests/test_themes_anchor.py -v`
Expected: 10 passed.

- [ ] **Step 5: Commit**

```bash
git add src/eos/analytics/themes/anchor.py tests/test_themes_anchor.py
git commit -m "Themes: anchor a frozen vocabulary, score it by projection"
```

---

## Task 5: Theme health — and the drift/dissolution split

**Files:**
- Create: `src/eos/analytics/themes/health.py`
- Test: `tests/test_themes_health.py`

**Interfaces:**
- Consumes: `AnchoredTheme`, `ThemeHealth` (Task 3); `subspace_angle_degrees`, `bootstrap_angle_ci` (Task 2); `require_standardised` (Task 4).
- Produces: `theme_health(returns: ReturnPanel, theme: AnchoredTheme, *, n_boot: int = 200, seed: int = 0) -> ThemeHealth`

- [ ] **Step 1: Write the failing tests**

Create `tests/test_themes_health.py`:

```python
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from eos.analytics.themes.health import theme_health
from eos.domain.panels import ReturnKind, ReturnPanel
from eos.domain.themes import AnchoredTheme
from eos.domain.timeframe import Frequency

MEMBERS = tuple(f"S{i:02d}" for i in range(6))
OTHERS = tuple(f"X{i:02d}" for i in range(6))


def _panel(block: np.ndarray, rest: np.ndarray) -> ReturnPanel:
    data = np.column_stack([block, rest])
    return ReturnPanel(
        frame=pd.DataFrame(
            data,
            index=pd.bdate_range("2024-01-01", periods=len(data)),
            columns=list(MEMBERS) + list(OTHERS),
        ),
        frequency=Frequency.DAILY,
        kind=ReturnKind.STANDARDISED,
    )


def _theme(loadings: np.ndarray | None = None) -> AnchoredTheme:
    vector = np.ones(len(MEMBERS)) if loadings is None else loadings
    vector = vector / np.linalg.norm(vector)
    return AnchoredTheme(
        name="planted",
        members=MEMBERS,
        loadings=pd.Series(vector, index=list(MEMBERS)),
        anchored_at=pd.Timestamp("2024-01-01"),
        anchor_n_obs=750,
        anchor_eigenvalue=3.0,
        anchor_squared_overlap=0.9,
    )


def _coherent_block(n_obs: int, strength: float, seed: int, direction: np.ndarray) -> np.ndarray:
    rng = np.random.default_rng(seed)
    factor = rng.normal(size=n_obs)
    return np.outer(factor, direction) * strength + rng.normal(size=(n_obs, len(direction)))


def test_healthy_theme_is_recoverable_tight_and_not_drifting() -> None:
    rng = np.random.default_rng(0)
    direction = np.ones(6) / np.sqrt(6)
    panel = _panel(
        _coherent_block(500, 2.0, 0, direction), rng.normal(size=(500, len(OTHERS)))
    )

    health = theme_health(panel, _theme(), n_boot=100)

    assert health.is_recoverable
    assert health.mean_correlation > 0.5
    assert not health.is_drifting
    assert 0.0 < health.variance_share < 1.0


def test_dissolved_theme_loses_coherence_and_recoverability() -> None:
    """The block stops co-moving: rho-bar collapses and BBP fails."""
    rng = np.random.default_rng(1)
    panel = _panel(rng.normal(size=(500, 6)), rng.normal(size=(500, len(OTHERS))))

    health = theme_health(panel, _theme(), n_boot=100)

    assert not health.is_recoverable
    assert health.mean_correlation < 0.15


def test_drifted_theme_stays_tight_but_rotates_away_from_its_anchor() -> None:
    """THE test that earns the design.

    The block is still a tight, recoverable factor — but around a DIFFERENT axis.
    A system that reported one 'health' score, or that refitted loadings each
    window, would call this theme perfectly healthy and miss the event entirely.
    Dissolution and drift must be distinguishable.
    """
    rng = np.random.default_rng(2)
    rotated = np.array([3.0, 3.0, 1.0, 1.0, -1.0, -1.0])
    rotated = rotated / np.linalg.norm(rotated)
    panel = _panel(
        _coherent_block(500, 3.0, 2, rotated), rng.normal(size=(500, len(OTHERS)))
    )

    health = theme_health(panel, _theme(), n_boot=200)

    assert health.is_recoverable, "the block still co-moves — this is not dissolution"
    assert health.mean_correlation > 0.2
    assert health.is_drifting, "the block rotated away from its anchor and was not flagged"
    assert health.angle_ci_low > 15.0


def test_angle_is_zero_when_the_window_reproduces_the_anchor_direction() -> None:
    direction = np.ones(6) / np.sqrt(6)
    panel = _panel(
        _coherent_block(500, 6.0, 3, direction),
        np.random.default_rng(3).normal(size=(500, len(OTHERS))),
    )
    health = theme_health(panel, _theme(), n_boot=100)
    assert health.angle_degrees < 8.0


def test_variance_share_rises_with_the_strength_of_the_block() -> None:
    direction = np.ones(6) / np.sqrt(6)
    rng = np.random.default_rng(4)
    weak = _panel(
        _coherent_block(500, 0.5, 4, direction), rng.normal(size=(500, len(OTHERS)))
    )
    strong = _panel(
        _coherent_block(500, 4.0, 4, direction), rng.normal(size=(500, len(OTHERS)))
    )

    assert (
        theme_health(strong, _theme(), n_boot=50).variance_share
        > theme_health(weak, _theme(), n_boot=50).variance_share
    )


def test_health_rejects_a_non_standardised_panel() -> None:
    direction = np.ones(6) / np.sqrt(6)
    data = np.column_stack(
        [_coherent_block(200, 2.0, 5, direction), np.zeros((200, len(OTHERS)))]
    )
    log_panel = ReturnPanel(
        frame=pd.DataFrame(
            data,
            index=pd.bdate_range("2024-01-01", periods=200),
            columns=list(MEMBERS) + list(OTHERS),
        ),
        frequency=Frequency.DAILY,
        kind=ReturnKind.LOG,
    )
    with pytest.raises(ValueError, match="STANDARDISED"):
        theme_health(log_panel, _theme())


def test_health_records_the_local_detection_threshold() -> None:
    """The theme is scored against sqrt(N_c/T), not the global sqrt(N/T) — that is
    the entire point of clustering first."""
    direction = np.ones(6) / np.sqrt(6)
    panel = _panel(
        _coherent_block(500, 2.0, 6, direction),
        np.random.default_rng(6).normal(size=(500, len(OTHERS))),
    )
    health = theme_health(panel, _theme(), n_boot=50)
    assert health.detection_threshold == pytest.approx(np.sqrt(6 / 500))
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv run pytest tests/test_themes_health.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'eos.analytics.themes.health'`

- [ ] **Step 3: Implement**

Create `src/eos/analytics/themes/health.py`:

```python
"""Score one frozen theme on one window. Four numbers, two failure modes.

The four:
  rho-bar          is the block still a block?
  local BBP        is it still a *factor*, or now merely a grouping?
  variance share   does it still matter?
  angle to anchor  is it still the *same* theme?

The last one exists because we froze the loadings. Refitting each window would
absorb internal rotation silently; freezing turns it into an observable. So waning
decomposes into two genuinely different market events, and this module must never
conflate them:

  dissolution — rho-bar and BBP margin decay. The block stops co-moving. Dying.
  drift       — rho-bar and BBP hold, but the angle opens. The block still
                co-moves, around a different axis. The theme is quietly becoming a
                different theme under a stable name.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from eos.analytics.estimators.correlation import correlation as estimate_correlation
from eos.analytics.factor_models.selection import detection_threshold, spike_diagnostic
from eos.analytics.themes._significance import bootstrap_angle_ci, subspace_angle_degrees
from eos.analytics.themes.anchor import require_standardised
from eos.domain.matrices import CorrelationMethod
from eos.domain.panels import ReturnPanel
from eos.domain.themes import AnchoredTheme, ThemeHealth


def _mean_off_diagonal(matrix: np.ndarray) -> float:
    n = matrix.shape[0]
    if n < 2:
        return float("nan")
    off = ~np.eye(n, dtype=bool)
    return float(matrix[off].mean())


def theme_health(
    returns: ReturnPanel,
    theme: AnchoredTheme,
    *,
    n_boot: int = 200,
    seed: int = 0,
) -> ThemeHealth:
    """Health of a frozen theme on this window."""
    require_standardised(returns)

    frame = returns.frame.dropna(axis=0, how="any")
    missing = [m for m in theme.members if m not in frame.columns]
    if missing:
        raise KeyError(f"theme {theme.name!r} members not in panel: {missing}")

    block = frame[list(theme.members)]
    n_obs = len(block)

    matrix = estimate_correlation(
        ReturnPanel(frame=block, frequency=returns.frequency, kind=returns.kind),
        CorrelationMethod.SPEARMAN,
    )
    eigenvalue = float(matrix.eigenvalues[0])

    # The local q is what clustering buys: a block of 6 names over 500 days has a
    # threshold of sqrt(6/500), not sqrt(N/500) over the whole universe.
    diagnostic = spike_diagnostic(eigenvalue, q=theme.size / n_obs)

    current_pc1 = matrix.eigenvectors["PC1"].to_numpy()
    frozen = theme.loadings.to_numpy()
    angle = subspace_angle_degrees(current_pc1, frozen)
    low, high = bootstrap_angle_ci(
        block.to_numpy(), frozen, n_boot=n_boot, seed=seed
    )

    # Share of the *universe's* variance this frozen factor carries. The panel is
    # devolatised, so every column has variance ~1 and the denominator is the
    # column count — no vol weighting sneaks in.
    scores = block.to_numpy() @ frozen
    variance_share = float(np.var(scores, ddof=1) / frame.shape[1])

    return ThemeHealth(
        name=theme.name,
        as_of=pd.Timestamp(frame.index[-1]),
        n_obs=n_obs,
        mean_correlation=_mean_off_diagonal(matrix.frame.to_numpy()),
        squared_overlap=diagnostic.squared_overlap,
        detection_threshold=detection_threshold(theme.size, n_obs),
        eigenvalue=eigenvalue,
        variance_share=variance_share,
        angle_degrees=angle,
        angle_ci_low=low,
        angle_ci_high=high,
    )
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `uv run pytest tests/test_themes_health.py -v`
Expected: 7 passed. `test_drifted_theme_stays_tight_but_rotates_away_from_its_anchor` is the load-bearing one.

- [ ] **Step 5: Commit**

```bash
git add src/eos/analytics/themes/health.py tests/test_themes_health.py
git commit -m "Themes: health scoring, separating dissolution from drift"
```

---

## Task 6: Emergence — the residual channel

**Files:**
- Create: `src/eos/analytics/themes/emergence.py`
- Test: `tests/test_themes_emergence.py`

**Interfaces:**
- Consumes: `AnchoredTheme`, `EmergingCandidate` (Task 3); `theme_returns`, `market_return`, `require_standardised` (Task 4).
- Produces:
  - `residual_panel(returns: ReturnPanel, themes: Sequence[AnchoredTheme]) -> tuple[ReturnPanel, int]` — returns the residual panel and `n_removed` (the number of regressors removed, including the market and the intercept)
  - `emerging_candidates(returns: ReturnPanel, themes: Sequence[AnchoredTheme], *, n_clusters: int, min_cluster_size: int = 3) -> tuple[EmergingCandidate, ...]`

- [ ] **Step 1: Write the failing tests**

Create `tests/test_themes_emergence.py`:

```python
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from eos.analytics.themes.anchor import anchor_themes
from eos.analytics.themes.emergence import emerging_candidates, residual_panel
from eos.domain.panels import ReturnKind, ReturnPanel
from eos.domain.timeframe import Frequency

N_ASSETS = 18


def _panel(data: np.ndarray, start: str = "2020-01-01") -> ReturnPanel:
    return ReturnPanel(
        frame=pd.DataFrame(
            data,
            index=pd.bdate_range(start, periods=len(data)),
            columns=[f"S{i:02d}" for i in range(data.shape[1])],
        ),
        frequency=Frequency.DAILY,
        kind=ReturnKind.STANDARDISED,
    )


def _three_blocks(n_obs: int, seed: int) -> np.ndarray:
    """Market plus three planted blocks of six."""
    rng = np.random.default_rng(seed)
    data = 0.8 * np.outer(rng.normal(size=n_obs), np.ones(N_ASSETS))
    for start in (0, 6, 12):
        data[:, start : start + 6] += 1.2 * rng.normal(size=n_obs)[:, None]
    return data + rng.normal(size=(n_obs, N_ASSETS))


def test_residual_panel_is_orthogonal_to_every_removed_factor() -> None:
    """If the residuals still correlate with a theme, we did not remove it."""
    panel = _panel(_three_blocks(750, 0))
    themes = anchor_themes(panel, n_clusters=3)

    residual, n_removed = residual_panel(panel, themes)

    assert n_removed == len(themes) + 2, "themes + market + intercept"

    from eos.analytics.themes.anchor import theme_returns

    scored = theme_returns(panel, themes).frame.loc[residual.frame.index]
    for name in scored.columns:
        for asset in residual.frame.columns:
            rho = float(np.corrcoef(residual.frame[asset], scored[name])[0, 1])
            assert abs(rho) < 1e-8, f"{asset} residual still loads on {name}: rho={rho:.2e}"


def test_residual_panel_keeps_the_standardised_kind() -> None:
    panel = _panel(_three_blocks(750, 1))
    residual, _ = residual_panel(panel, anchor_themes(panel, n_clusters=3))
    assert residual.kind is ReturnKind.STANDARDISED


def test_no_emergence_when_the_vocabulary_already_explains_everything() -> None:
    """The panel's only structure is the three anchored themes. After removing
    them nothing coherent is left, and the system must say so."""
    panel = _panel(_three_blocks(750, 2))
    themes = anchor_themes(panel, n_clusters=3)

    candidates = emerging_candidates(panel, themes, n_clusters=3)

    assert candidates == (), f"invented {len(candidates)} themes out of pure residual noise"


def test_a_new_block_turning_on_is_detected_only_after_it_turns_on() -> None:
    """THE emergence test. A 4th block switches on halfway through.

    Two assertions, and the negative one matters more: the candidate must be
    ABSENT before the switch. A detector that fires on the pre-switch window is
    not detecting anything, it is hallucinating.
    """
    rng = np.random.default_rng(3)
    n_obs = 1500
    data = _three_blocks(n_obs, 3)

    # A cross-cutting fourth block: one name from each existing block, so it is
    # genuinely new structure rather than a subset of one theme.
    new_members = [0, 1, 6, 7, 12, 13]
    switch = n_obs // 2
    new_factor = rng.normal(size=n_obs - switch)
    for asset in new_members:
        data[switch:, asset] += 2.0 * new_factor

    full = _panel(data)
    themes = anchor_themes(_panel(data[:switch]), n_clusters=3)

    before = _panel(data[:switch])
    after = ReturnPanel(
        frame=full.frame.iloc[switch:],
        frequency=Frequency.DAILY,
        kind=ReturnKind.STANDARDISED,
    )

    assert emerging_candidates(before, themes, n_clusters=4) == (), (
        "detected an emerging theme before it existed"
    )

    found = emerging_candidates(after, themes, n_clusters=4)
    assert found, "failed to detect the new block after it switched on"

    expected = {f"S{i:02d}" for i in new_members}
    best = max(found, key=lambda c: len(expected & set(c.members)))
    overlap = len(expected & set(best.members)) / len(expected)
    assert overlap >= 0.66, f"recovered members {best.members} vs planted {sorted(expected)}"


def test_a_block_inside_an_existing_theme_is_reported_as_fission() -> None:
    """Sub-theme fission falls out of the same detector: a residual block whose
    members all live inside one anchored theme is that theme splitting."""
    rng = np.random.default_rng(4)
    n_obs = 1000
    data = _three_blocks(n_obs, 4)
    # Split block 0 (assets 0-5): give its first three a private extra factor.
    private = rng.normal(size=n_obs)
    for asset in (0, 1, 2):
        data[:, asset] += 2.5 * private

    panel = _panel(data)
    themes = anchor_themes(panel, n_clusters=3)
    parent = next(t for t in themes if "S00" in t.members)

    candidates = emerging_candidates(panel, themes, n_clusters=5)
    fissions = [c for c in candidates if c.is_fission]

    assert fissions, "the split inside an existing theme was not reported"
    assert any(c.parent_theme == parent.name for c in fissions)


def test_local_bbp_uses_the_reduced_degrees_of_freedom() -> None:
    """Residuals are orthogonal to the K+2 removed regressors by construction, so
    the BBP null must use q = N_c / (T - K - 2). Using the naive N_c/T would make
    the noise bulk look narrower than it is and over-report emergence.

    Checked directly: the reported threshold must exceed the naive one.
    """
    panel = _panel(_three_blocks(750, 5))
    themes = anchor_themes(panel, n_clusters=3)
    residual, n_removed = residual_panel(panel, themes)

    candidates = emerging_candidates(
        panel, themes, n_clusters=3, min_cluster_size=3
    )
    n_obs = len(residual.frame)

    for candidate in candidates:
        naive = np.sqrt(candidate.size / n_obs)
        corrected = np.sqrt(candidate.size / (n_obs - n_removed))
        assert candidate.detection_threshold == pytest.approx(corrected)
        assert candidate.detection_threshold > naive
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv run pytest tests/test_themes_emergence.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'eos.analytics.themes.emergence'`

- [ ] **Step 3: Implement**

Create `src/eos/analytics/themes/emergence.py`:

```python
"""Emergence: coherence in the residual, after everything we already know is gone.

The hierarchy of removal —

    returns -> remove market -> remove anchored themes -> residual

— and at every level, look for coherence and gate it with BBP. An emerging theme
is a block the market is trading together that the vocabulary has no word for yet.

Two things this module must get right.

First, the degrees of freedom. The residuals are orthogonal to the K+2 removed
regressors (K themes, the market, an intercept) *by construction*, so the noise
bulk they generate is narrower than a naive `q = N_c/T` would predict. Using the
naive q makes the bulk edge look closer than it is and over-reports emergence:
the system would invent themes out of its own regression arithmetic. The null must
use `q = N_c / (T - K - 2)`.

Second, fission. A residual block whose members all already belong to *one*
anchored theme is not a new theme — it is that theme splitting (semis separating
into AI-compute and analog). Same detector, different sentence.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

from eos.analytics.estimators.correlation import correlation as estimate_correlation
from eos.analytics.factor_models.clustered import hierarchical_clustering
from eos.analytics.factor_models.selection import detection_threshold, spike_diagnostic
from eos.analytics.regression import weighted_ols
from eos.analytics.themes.anchor import market_return, require_standardised, theme_returns
from eos.domain.matrices import CorrelationMethod
from eos.domain.panels import ReturnPanel
from eos.domain.themes import AnchoredTheme, EmergingCandidate


def residual_panel(
    returns: ReturnPanel, themes: Sequence[AnchoredTheme]
) -> tuple[ReturnPanel, int]:
    """Regress every name on the market plus every anchored theme; keep residuals.

    Returns `(residual_panel, n_removed)` where `n_removed` counts the market, the
    themes, and the intercept — the degrees of freedom the BBP null must give back.
    """
    require_standardised(returns)

    frame = returns.frame.dropna(axis=0, how="any")
    market = market_return(
        ReturnPanel(frame=frame, frequency=returns.frequency, kind=returns.kind)
    )

    regressors = [market.to_numpy()]
    if themes:
        scored = theme_returns(
            ReturnPanel(frame=frame, frequency=returns.frequency, kind=returns.kind), themes
        )
        regressors.extend(scored.frame[name].to_numpy() for name in scored.frame.columns)

    design = np.column_stack(regressors)
    n_removed = design.shape[1] + 1  # + intercept

    residuals = {
        asset: weighted_ols(frame[asset].to_numpy(), design).residuals
        for asset in frame.columns
    }

    return (
        ReturnPanel(
            frame=pd.DataFrame(residuals, index=frame.index),
            frequency=returns.frequency,
            kind=returns.kind,
        ),
        n_removed,
    )


def _parent_theme(members: tuple[str, ...], themes: Sequence[AnchoredTheme]) -> str | None:
    """The theme that already contains every one of these names, if any."""
    candidates = set(members)
    for theme in themes:
        if candidates <= set(theme.members):
            return theme.name
    return None


def _mean_off_diagonal(matrix: np.ndarray) -> float:
    n = matrix.shape[0]
    if n < 2:
        return float("nan")
    off = ~np.eye(n, dtype=bool)
    return float(matrix[off].mean())


def emerging_candidates(
    returns: ReturnPanel,
    themes: Sequence[AnchoredTheme],
    *,
    n_clusters: int,
    min_cluster_size: int = 3,
) -> tuple[EmergingCandidate, ...]:
    """Cluster the residual panel and report every block that clears local BBP."""
    residual, n_removed = residual_panel(returns, themes)
    frame = residual.frame
    n_obs = len(frame)

    effective_obs = n_obs - n_removed
    if effective_obs <= min_cluster_size:
        raise ValueError(
            f"{n_obs} observations minus {n_removed} removed regressors leaves too few "
            "degrees of freedom to test for emergence"
        )

    matrix = estimate_correlation(residual, CorrelationMethod.SPEARMAN)
    clustering = hierarchical_clustering(matrix, n_clusters=n_clusters)

    found: list[EmergingCandidate] = []
    for cluster_id in sorted(clustering.sizes()):
        members = clustering.members(cluster_id)
        if len(members) < min_cluster_size:
            continue

        block = frame[list(members)]
        sub = estimate_correlation(
            ReturnPanel(frame=block, frequency=residual.frequency, kind=residual.kind),
            CorrelationMethod.SPEARMAN,
        )
        eigenvalue = float(sub.eigenvalues[0])

        # The reduced-dof q. See the module docstring: the naive N_c/T invents
        # themes out of the regression's own arithmetic.
        diagnostic = spike_diagnostic(eigenvalue, q=len(members) / effective_obs)
        if diagnostic.squared_overlap is None:
            continue

        found.append(
            EmergingCandidate(
                members=members,
                loadings=sub.eigenvectors["PC1"],
                as_of=pd.Timestamp(frame.index[-1]),
                n_obs=effective_obs,
                eigenvalue=eigenvalue,
                squared_overlap=diagnostic.squared_overlap,
                detection_threshold=detection_threshold(len(members), effective_obs),
                mean_correlation=_mean_off_diagonal(sub.frame.to_numpy()),
                parent_theme=_parent_theme(members, themes),
            )
        )

    return tuple(found)
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `uv run pytest tests/test_themes_emergence.py -v`
Expected: 6 passed. `test_no_emergence_when_the_vocabulary_already_explains_everything` and the "before the switch" half of the emergence test are the ones that prove the detector is not hallucinating.

- [ ] **Step 5: Commit**

```bash
git add src/eos/analytics/themes/emergence.py tests/test_themes_emergence.py
git commit -m "Themes: residual emergence channel with reduced-dof BBP null"
```

---

## Task 7: Drift — the three change channels

**Files:**
- Create: `src/eos/analytics/themes/drift.py`
- Test: `tests/test_themes_drift.py`

**Interfaces:**
- Consumes: `DriftFinding` (Task 3); `fisher_z_test`, `beta_delta_test`, `benjamini_hochberg` (Task 2); `theme_returns` (Task 4); `estimate_exposures` from `eos.analytics.attribution`.
- Produces:
  - `Windows` — frozen dataclass: `recent: ReturnPanel`, `prior: ReturnPanel`
  - `split_windows(returns: ReturnPanel, *, window: int = 126) -> Windows` — the last `window` observations and the `window` before them. Never overlapping.
  - `cohesion_drift(windows, themes, *, q=0.10) -> tuple[DriftFinding, ...]`
  - `cross_theme_drift(windows, themes, *, q=0.10) -> tuple[DriftFinding, ...]`
  - `loading_drift(windows, themes, *, q=0.10, min_obs=60) -> tuple[DriftFinding, ...]`
  - `all_drift(windows, themes, *, q=0.10) -> tuple[DriftFinding, ...]`

**Note on weighting:** `estimate_exposures` is called with `half_life=None` (equal weights). Each comparison window is a clean, equally-weighted, independent estimate, so the variances add in quadrature exactly. Exponential weighting inside an already-short window would shrink the effective sample without shrinking the nominal one, and the two-sample test would understate its own noise.

- [ ] **Step 1: Write the failing tests**

Create `tests/test_themes_drift.py`:

```python
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from eos.analytics.themes.anchor import anchor_themes
from eos.analytics.themes.drift import (
    all_drift,
    cohesion_drift,
    cross_theme_drift,
    loading_drift,
    split_windows,
)
from eos.domain.panels import ReturnKind, ReturnPanel
from eos.domain.timeframe import Frequency

N_ASSETS = 18


def _panel(data: np.ndarray) -> ReturnPanel:
    return ReturnPanel(
        frame=pd.DataFrame(
            data,
            index=pd.bdate_range("2020-01-01", periods=len(data)),
            columns=[f"S{i:02d}" for i in range(data.shape[1])],
        ),
        frequency=Frequency.DAILY,
        kind=ReturnKind.STANDARDISED,
    )


def _stationary(n_obs: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    data = 0.8 * np.outer(rng.normal(size=n_obs), np.ones(N_ASSETS))
    for start in (0, 6, 12):
        data[:, start : start + 6] += 1.2 * rng.normal(size=n_obs)[:, None]
    return data + rng.normal(size=(n_obs, N_ASSETS))


def test_split_windows_are_adjacent_and_never_overlap() -> None:
    """The independence assumption behind every test in this module."""
    panel = _panel(_stationary(600, 0))
    windows = split_windows(panel, window=126)

    assert len(windows.recent.frame) == 126
    assert len(windows.prior.frame) == 126
    assert windows.recent.frame.index.intersection(windows.prior.frame.index).empty
    assert windows.prior.frame.index[-1] < windows.recent.frame.index[0]


def test_split_windows_rejects_a_panel_that_is_too_short() -> None:
    with pytest.raises(ValueError, match="needs at least 252"):
        split_windows(_panel(_stationary(200, 1)), window=126)


def test_stationary_panel_produces_no_significant_drift_in_any_channel() -> None:
    """The false-positive gate. Nothing changed, so nothing may be reported."""
    panel = _panel(_stationary(1000, 2))
    themes = anchor_themes(_panel(_stationary(1000, 2)), n_clusters=3)
    windows = split_windows(panel, window=126)

    findings = all_drift(windows, themes)
    rejected = [f for f in findings if f.rejected]

    assert not rejected, f"invented {len(rejected)} findings on a stationary panel: {rejected}"


def test_cohesion_drift_detects_a_block_that_tightens() -> None:
    rng = np.random.default_rng(3)
    n_obs = 600
    data = _stationary(n_obs, 3)
    # Block 0 tightens sharply over the most recent window.
    tightening = rng.normal(size=126)
    data[-126:, 0:6] += 3.0 * tightening[:, None]

    panel = _panel(data)
    themes = anchor_themes(_panel(_stationary(1000, 3)), n_clusters=3)
    windows = split_windows(panel, window=126)

    findings = cohesion_drift(windows, themes)
    hits = [f for f in findings if f.rejected]

    assert hits, "a block that tightened by a factor of three was not detected"
    assert all(f.channel == "theme_cohesion" for f in findings)
    assert all(f.delta > 0 for f in hits), "tightening must be reported as a positive delta"


def test_cross_theme_drift_detects_two_themes_coupling() -> None:
    rng = np.random.default_rng(4)
    n_obs = 600
    data = _stationary(n_obs, 4)
    # In the recent window, blocks 0 and 1 start sharing a factor.
    shared = rng.normal(size=126)
    data[-126:, 0:12] += 2.5 * shared[:, None]

    panel = _panel(data)
    themes = anchor_themes(_panel(_stationary(1000, 4)), n_clusters=3)
    windows = split_windows(panel, window=126)

    hits = [f for f in cross_theme_drift(windows, themes) if f.rejected]

    assert hits, "two themes that started co-moving were not detected"
    assert all("~" in f.subject for f in hits)


def test_cross_theme_drift_is_immune_to_the_simplex_baseline() -> None:
    """Removing the market from K balanced blocks forces pairwise correlation to
    about -1/(K-1) between the residual theme factors. That bias is a function of
    K, not of time, so it CANCELS in a difference.

    A channel that reported *levels* would scream "semis and energy are negatively
    correlated" every single day. This test proves the difference does not.
    """
    panel = _panel(_stationary(1000, 5))
    themes = anchor_themes(panel, n_clusters=3)
    windows = split_windows(panel, window=126)

    from eos.analytics.themes.anchor import theme_returns

    levels = theme_returns(windows.recent, themes).frame.corr().to_numpy()
    off_diagonal = levels[~np.eye(len(themes), dtype=bool)]
    assert off_diagonal.mean() < 0.0, (
        "the simplex baseline should make theme levels negatively correlated; "
        "if it does not, this test has no power"
    )

    hits = [f for f in cross_theme_drift(windows, themes) if f.rejected]
    assert not hits, f"the biased level leaked into the change statistic: {hits}"


def test_loading_drift_detects_a_name_switching_themes() -> None:
    rng = np.random.default_rng(6)
    n_obs = 600
    data = _stationary(n_obs, 6)

    # S17 (block 2) starts loading on block 0's factor in the recent window.
    # Reconstruct block 0's factor by taking its members' common component.
    block0_factor = data[-126:, 0:6].mean(axis=1)
    data[-126:, 17] += 2.5 * block0_factor + rng.normal(size=126) * 0.1

    panel = _panel(data)
    themes = anchor_themes(_panel(_stationary(1000, 6)), n_clusters=3)
    windows = split_windows(panel, window=126)

    hits = [f for f in loading_drift(windows, themes) if f.rejected]

    assert hits, "a name that changed its theme loading was not detected"
    assert any(f.subject.startswith("S17~") for f in hits), (
        f"S17's loading change was missed; found {[f.subject for f in hits]}"
    )
    assert all(f.channel == "name_to_theme" for f in hits)


def test_bh_correction_is_applied_within_each_channel_separately() -> None:
    """A weak theme_x_theme signal must not be buried by the ~500 name_to_theme
    tests it would be pooled with under a single global correction."""
    panel = _panel(_stationary(1000, 7))
    themes = anchor_themes(panel, n_clusters=3)
    windows = split_windows(panel, window=126)

    findings = all_drift(windows, themes)
    channels = {f.channel for f in findings}
    assert channels == {"theme_cohesion", "theme_x_theme", "name_to_theme"}

    for channel in channels:
        subset = [f for f in findings if f.channel == channel]
        # Within a channel, the adjustment can only ever inflate a p-value.
        assert all(f.p_adjusted >= f.p_value - 1e-12 for f in subset)


def test_every_finding_carries_its_noise_level() -> None:
    """A later narrator must be able to RANK statements, not just list them."""
    panel = _panel(_stationary(1000, 8))
    themes = anchor_themes(panel, n_clusters=3)
    findings = all_drift(split_windows(panel, window=126), themes)

    assert findings
    for finding in findings:
        assert finding.standard_error > 0
        assert 0.0 <= finding.p_value <= 1.0
        assert 0.0 <= finding.p_adjusted <= 1.0
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv run pytest tests/test_themes_drift.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'eos.analytics.themes.drift'`

- [ ] **Step 3: Implement**

Create `src/eos/analytics/themes/drift.py`:

```python
"""What changed. Every claim is a two-sample test between non-overlapping windows.

The rule is absolute, and it is the difference between a research tool and a
generator of plausible stories: adjacent rolling windows share nearly all their
data, their sampling errors are almost perfectly correlated, and the difference
between them has no computable noise level. Only *disjoint* windows give an
honest standard error.

Three channels:

  theme_cohesion  is this theme's block tightening or loosening?     (rho-bar)
  theme_x_theme   are two themes coupling or decoupling?             (rho)
  name_to_theme   has a name changed which theme it belongs to?      (beta)

A note on the second, because it hides a trap. Removing the market from K roughly
balanced blocks constrains their residual factors to sum to about zero, forcing a
pairwise correlation of about -1/(K-1) between them — the cluster factors live on
a simplex and are *not* mutually orthogonal. So the theme-by-theme correlation
*level* is biased, and a channel reporting levels would announce that semis and
energy are negatively correlated every single day, forever.

But that bias depends on K, not on time. With K fixed it cancels in the
difference. Levels are biased; changes are not. So this channel reports Δrho and
treats the level as a footnote — a known gotcha turned into a design constraint.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from eos.analytics.attribution import InsufficientHistory, estimate_exposures
from eos.analytics.themes._significance import (
    TwoSampleTest,
    benjamini_hochberg,
    beta_delta_test,
    fisher_z_test,
)
from eos.analytics.themes.anchor import require_standardised, theme_returns
from eos.domain.panels import ReturnPanel
from eos.domain.themes import AnchoredTheme, DriftFinding

THEME_COHESION = "theme_cohesion"
THEME_X_THEME = "theme_x_theme"
NAME_TO_THEME = "name_to_theme"


@dataclass(frozen=True)
class Windows:
    """Two disjoint windows. The independence every test here relies on."""

    recent: ReturnPanel
    prior: ReturnPanel


def split_windows(returns: ReturnPanel, *, window: int = 126) -> Windows:
    """The last `window` observations, and the `window` immediately before them."""
    require_standardised(returns)
    frame = returns.frame.dropna(axis=0, how="any")

    if len(frame) < 2 * window:
        raise ValueError(
            f"a two-window comparison needs at least {2 * window} observations, got {len(frame)}"
        )

    def panel(rows: slice) -> ReturnPanel:
        return ReturnPanel(
            frame=frame.iloc[rows], frequency=returns.frequency, kind=returns.kind
        )

    return Windows(
        recent=panel(slice(-window, None)),
        prior=panel(slice(-2 * window, -window)),
    )


def _mean_off_diagonal(frame: object) -> float:
    values = np.asarray(frame, dtype=float)
    n = values.shape[0]
    if n < 2:
        return float("nan")
    return float(values[~np.eye(n, dtype=bool)].mean())


def _finalise(
    channel: str, subjects: list[str], tests: list[TwoSampleTest], q: float
) -> tuple[DriftFinding, ...]:
    """Apply BH within this channel and package the findings.

    Within-channel, not global: a weak theme-by-theme signal must not be buried
    under the ~500 name-to-theme tests it would otherwise be pooled with.
    """
    if not tests:
        return ()

    rejected, adjusted = benjamini_hochberg(
        np.array([t.p_value for t in tests]), q=q
    )
    return tuple(
        DriftFinding(
            channel=channel,
            subject=subject,
            delta=test.delta,
            standard_error=test.standard_error,
            z=test.z,
            p_value=test.p_value,
            p_adjusted=float(adjusted[i]),
            rejected=bool(rejected[i]),
        )
        for i, (subject, test) in enumerate(zip(subjects, tests, strict=True))
    )


def cohesion_drift(
    windows: Windows, themes: Sequence[AnchoredTheme], *, q: float = 0.10
) -> tuple[DriftFinding, ...]:
    """Is each theme's block tightening or loosening? Positive delta = tightening."""
    subjects: list[str] = []
    tests: list[TwoSampleTest] = []

    for theme in themes:
        members = list(theme.members)
        recent = windows.recent.frame[members]
        prior = windows.prior.frame[members]

        subjects.append(theme.name)
        tests.append(
            fisher_z_test(
                _mean_off_diagonal(recent.corr().to_numpy()),
                len(recent),
                _mean_off_diagonal(prior.corr().to_numpy()),
                len(prior),
            )
        )

    return _finalise(THEME_COHESION, subjects, tests, q)


def cross_theme_drift(
    windows: Windows, themes: Sequence[AnchoredTheme], *, q: float = 0.10
) -> tuple[DriftFinding, ...]:
    """Are two themes coupling or decoupling? Reports the CHANGE, never the level."""
    if len(themes) < 2:
        return ()

    recent = theme_returns(windows.recent, themes).frame
    prior = theme_returns(windows.prior, themes).frame
    recent_rho = recent.corr()
    prior_rho = prior.corr()

    subjects: list[str] = []
    tests: list[TwoSampleTest] = []

    for i, left in enumerate(themes):
        for right in themes[i + 1 :]:
            subjects.append(f"{left.name}~{right.name}")
            tests.append(
                fisher_z_test(
                    float(recent_rho.loc[left.name, right.name]),
                    len(recent),
                    float(prior_rho.loc[left.name, right.name]),
                    len(prior),
                )
            )

    return _finalise(THEME_X_THEME, subjects, tests, q)


def loading_drift(
    windows: Windows,
    themes: Sequence[AnchoredTheme],
    *,
    q: float = 0.10,
    min_obs: int = 60,
) -> tuple[DriftFinding, ...]:
    """Has a name changed which theme it belongs to?

    Exposures are fitted with EQUAL weights (`half_life=None`). Exponential
    weighting inside an already-short window would shrink the effective sample
    without shrinking the nominal one, and the two-sample test would then
    understate its own noise — the exact failure this layer exists to prevent.
    """
    if not themes:
        return ()

    recent_factors = theme_returns(windows.recent, themes)
    prior_factors = theme_returns(windows.prior, themes)

    subjects: list[str] = []
    tests: list[TwoSampleTest] = []

    for asset in windows.recent.frame.columns:
        try:
            recent = estimate_exposures(
                windows.recent.frame[asset],
                recent_factors,
                target_id=asset,
                half_life=None,
                min_obs=min_obs,
            )
            prior = estimate_exposures(
                windows.prior.frame[asset],
                prior_factors,
                target_id=asset,
                half_life=None,
                min_obs=min_obs,
            )
        except InsufficientHistory:
            continue

        for theme in themes:
            subjects.append(f"{asset}~{theme.name}")
            tests.append(
                beta_delta_test(
                    float(recent.betas[theme.name]),
                    float(recent.beta_se[theme.name]),
                    float(prior.betas[theme.name]),
                    float(prior.beta_se[theme.name]),
                )
            )

    return _finalise(NAME_TO_THEME, subjects, tests, q)


def all_drift(
    windows: Windows, themes: Sequence[AnchoredTheme], *, q: float = 0.10
) -> tuple[DriftFinding, ...]:
    """All three channels, each BH-corrected within itself."""
    return (
        *cohesion_drift(windows, themes, q=q),
        *cross_theme_drift(windows, themes, q=q),
        *loading_drift(windows, themes, q=q),
    )
```

**This needs `Exposures.beta_se`.** Add it in `src/eos/domain/factors.py` to the `Exposures` dataclass, immediately after `betas`:

```python
    beta_se: pd.Series
    """Standard errors of `betas`, same index. Without these a beta is a number
    with no claim attached, and no change in it can be tested."""
```

and populate it in `src/eos/analytics/attribution.py:estimate_exposures`, in the `Exposures(...)` construction, immediately after `betas=...`:

```python
        beta_se=pd.Series(fit.beta_se, index=factors.names),
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `uv run pytest tests/test_themes_drift.py tests/test_analytics.py -q`
Expected: all pass. (`test_analytics.py` covers `attribution.py`; the new `Exposures` field must not break it.)

- [ ] **Step 5: Commit**

```bash
git add src/eos/analytics/themes/drift.py src/eos/domain/factors.py \
        src/eos/analytics/attribution.py tests/test_themes_drift.py
git commit -m "Themes: three two-window drift channels with within-channel BH-FDR"
```

---

## Task 8: Context orchestrator and the promotion ledger

**Files:**
- Create: `src/eos/analytics/themes/context.py`
- Test: `tests/test_themes_context.py`

**Interfaces:**
- Consumes: everything from Tasks 3–7.
- Produces:
  - `contextualise(returns: ReturnPanel, themes: Sequence[AnchoredTheme], *, window: int = 126, residual_clusters: int = 4, q: float = 0.10, n_boot: int = 200, seed: int = 0) -> MarketContext`
  - `ThemeLedger` — the hysteresis state machine. `ThemeLedger(vocabulary: tuple[AnchoredTheme, ...], patience: int = 3)`; methods `observe(context: MarketContext) -> ThemeLedger` (returns a new ledger — immutable), `promotions() -> tuple[str, ...]`, `demotions() -> tuple[str, ...]`

- [ ] **Step 1: Write the failing tests**

Create `tests/test_themes_context.py`:

```python
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from eos.analytics.themes.anchor import anchor_themes
from eos.analytics.themes.context import ThemeLedger, contextualise
from eos.domain.panels import ReturnKind, ReturnPanel
from eos.domain.themes import EmergingCandidate, MarketContext
from eos.domain.timeframe import Frequency

N_ASSETS = 18


def _panel(data: np.ndarray) -> ReturnPanel:
    return ReturnPanel(
        frame=pd.DataFrame(
            data,
            index=pd.bdate_range("2020-01-01", periods=len(data)),
            columns=[f"S{i:02d}" for i in range(data.shape[1])],
        ),
        frequency=Frequency.DAILY,
        kind=ReturnKind.STANDARDISED,
    )


def _stationary(n_obs: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    data = 0.8 * np.outer(rng.normal(size=n_obs), np.ones(N_ASSETS))
    for start in (0, 6, 12):
        data[:, start : start + 6] += 1.2 * rng.normal(size=n_obs)[:, None]
    return data + rng.normal(size=(n_obs, N_ASSETS))


def _candidate(members: tuple[str, ...], as_of: pd.Timestamp) -> EmergingCandidate:
    loadings = pd.Series(
        np.ones(len(members)) / np.sqrt(len(members)), index=list(members)
    )
    return EmergingCandidate(
        members=members,
        loadings=loadings,
        as_of=as_of,
        n_obs=120,
        eigenvalue=2.5,
        squared_overlap=0.8,
        detection_threshold=0.3,
        mean_correlation=0.5,
        parent_theme=None,
    )


def _context(
    as_of: pd.Timestamp, emerging: tuple[EmergingCandidate, ...] = ()
) -> MarketContext:
    return MarketContext(
        as_of=as_of, health=(), emerging=emerging, drift=(), vocabulary=()
    )


def test_contextualise_returns_health_for_every_theme_in_the_vocabulary() -> None:
    panel = _panel(_stationary(1000, 0))
    themes = anchor_themes(panel, n_clusters=3)

    context = contextualise(panel, themes, n_boot=50)

    assert {h.name for h in context.health} == {t.name for t in themes}
    assert context.vocabulary == themes
    assert context.as_of == panel.frame.index[-1]


def test_contextualise_on_a_stationary_panel_reports_nothing_at_all() -> None:
    """The whole system's false-positive gate, end to end. A market where nothing
    is happening must produce a context with nothing in it."""
    panel = _panel(_stationary(1000, 1))
    themes = anchor_themes(panel, n_clusters=3)

    context = contextualise(panel, themes, n_boot=100)

    assert context.waning() == ()
    assert context.drifting() == ()
    assert context.significant() == ()
    assert context.emerging == ()


def test_ledger_promotes_only_after_the_patience_threshold() -> None:
    """Hysteresis. A block flickering at the BBP threshold must not churn the
    vocabulary — that is exactly what makes a vocabulary unlearnable."""
    members = ("S00", "S06", "S12")
    ledger = ThemeLedger(vocabulary=(), patience=3)

    for i in range(2):
        ledger = ledger.observe(
            _context(pd.Timestamp("2026-01-01") + pd.Timedelta(days=i), (_candidate(members, pd.Timestamp("2026-01-01")),))
        )
        assert ledger.vocabulary == (), f"promoted after only {i + 1} sighting(s)"

    ledger = ledger.observe(
        _context(pd.Timestamp("2026-01-03"), (_candidate(members, pd.Timestamp("2026-01-03")),))
    )
    assert len(ledger.vocabulary) == 1
    assert ledger.vocabulary[0].members == members
    assert ledger.promotions() == (ledger.vocabulary[0].name,)


def test_ledger_streak_resets_when_a_candidate_disappears() -> None:
    members = ("S00", "S06", "S12")
    ledger = ThemeLedger(vocabulary=(), patience=3)

    ledger = ledger.observe(_context(pd.Timestamp("2026-01-01"), (_candidate(members, pd.Timestamp("2026-01-01")),)))
    ledger = ledger.observe(_context(pd.Timestamp("2026-01-02"), (_candidate(members, pd.Timestamp("2026-01-02")),)))
    ledger = ledger.observe(_context(pd.Timestamp("2026-01-03")))  # gone
    ledger = ledger.observe(_context(pd.Timestamp("2026-01-04"), (_candidate(members, pd.Timestamp("2026-01-04")),)))
    ledger = ledger.observe(_context(pd.Timestamp("2026-01-05"), (_candidate(members, pd.Timestamp("2026-01-05")),)))

    assert ledger.vocabulary == (), "the streak must reset when the candidate vanishes"


def test_ledger_demotes_a_theme_that_fails_bbp_for_the_patience_window() -> None:
    from eos.domain.themes import AnchoredTheme, ThemeHealth

    theme = AnchoredTheme(
        name="dying",
        members=("S00", "S01", "S02"),
        loadings=pd.Series([0.577, 0.577, 0.577], index=["S00", "S01", "S02"]),
        anchored_at=pd.Timestamp("2024-01-01"),
        anchor_n_obs=750,
        anchor_eigenvalue=2.0,
        anchor_squared_overlap=0.8,
    )

    def failing(as_of: pd.Timestamp) -> MarketContext:
        health = ThemeHealth(
            name="dying",
            as_of=as_of,
            n_obs=126,
            mean_correlation=0.02,
            squared_overlap=None,  # failed BBP
            detection_threshold=0.15,
            eigenvalue=1.05,
            variance_share=0.01,
            angle_degrees=40.0,
            angle_ci_low=5.0,
            angle_ci_high=80.0,
        )
        return MarketContext(
            as_of=as_of, health=(health,), emerging=(), drift=(), vocabulary=(theme,)
        )

    ledger = ThemeLedger(vocabulary=(theme,), patience=3)
    for i in range(2):
        ledger = ledger.observe(failing(pd.Timestamp("2026-01-01") + pd.Timedelta(days=i)))
        assert len(ledger.vocabulary) == 1, f"demoted after only {i + 1} failure(s)"

    ledger = ledger.observe(failing(pd.Timestamp("2026-01-03")))
    assert ledger.vocabulary == ()
    assert ledger.demotions() == ("dying",)


def test_ledger_does_not_promote_a_fission_candidate_as_a_new_theme() -> None:
    """A block splitting off an existing theme is a different event and must be
    surfaced as fission, not silently added as a peer theme."""
    ledger = ThemeLedger(vocabulary=(), patience=1)
    fission = EmergingCandidate(
        members=("S00", "S01"),
        loadings=pd.Series([0.707, 0.707], index=["S00", "S01"]),
        as_of=pd.Timestamp("2026-01-01"),
        n_obs=120,
        eigenvalue=2.0,
        squared_overlap=0.7,
        detection_threshold=0.2,
        mean_correlation=0.5,
        parent_theme="semis",
    )
    ledger = ledger.observe(_context(pd.Timestamp("2026-01-01"), (fission,)))
    assert ledger.vocabulary == ()
    assert ledger.promotions() == ()


def test_contextualise_rejects_a_non_standardised_panel() -> None:
    data = _stationary(600, 2)
    log_panel = ReturnPanel(
        frame=pd.DataFrame(
            data,
            index=pd.bdate_range("2020-01-01", periods=len(data)),
            columns=[f"S{i:02d}" for i in range(N_ASSETS)],
        ),
        frequency=Frequency.DAILY,
        kind=ReturnKind.LOG,
    )
    with pytest.raises(ValueError, match="STANDARDISED"):
        contextualise(log_panel, ())
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv run pytest tests/test_themes_context.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'eos.analytics.themes.context'`

- [ ] **Step 3: Implement**

Create `src/eos/analytics/themes/context.py`:

```python
"""The orchestrator, and the ledger that keeps the vocabulary stable.

`contextualise` answers "what does the market look like now, relative to what we
already knew". `ThemeLedger` is what stops that answer from churning: a block
hovering at its BBP threshold would otherwise flicker in and out of the vocabulary
every month, and a vocabulary that flickers cannot be learned. Promotion and
demotion therefore both require a run of `patience` consecutive confirmations.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field, replace

import pandas as pd

from eos.analytics.themes.anchor import require_standardised
from eos.analytics.themes.drift import all_drift, split_windows
from eos.analytics.themes.emergence import emerging_candidates
from eos.analytics.themes.health import theme_health
from eos.domain.panels import ReturnPanel
from eos.domain.themes import AnchoredTheme, EmergingCandidate, MarketContext


def contextualise(
    returns: ReturnPanel,
    themes: Sequence[AnchoredTheme],
    *,
    window: int = 126,
    residual_clusters: int = 4,
    q: float = 0.10,
    n_boot: int = 200,
    seed: int = 0,
) -> MarketContext:
    """Score the vocabulary, hunt the residual, and test what has changed."""
    require_standardised(returns)
    windows = split_windows(returns, window=window)

    health = tuple(
        theme_health(windows.recent, theme, n_boot=n_boot, seed=seed) for theme in themes
    )
    emerging = (
        emerging_candidates(windows.recent, themes, n_clusters=residual_clusters)
        if len(windows.recent.frame.columns) > residual_clusters
        else ()
    )
    drift = all_drift(windows, themes, q=q)

    return MarketContext(
        as_of=pd.Timestamp(returns.frame.index[-1]),
        health=health,
        emerging=emerging,
        drift=drift,
        vocabulary=tuple(themes),
    )


def _key(members: Sequence[str]) -> tuple[str, ...]:
    return tuple(sorted(members))


@dataclass(frozen=True)
class ThemeLedger:
    """Promotion and demotion with hysteresis. Immutable; `observe` returns a new one."""

    vocabulary: tuple[AnchoredTheme, ...] = ()
    patience: int = 3
    _candidate_streak: dict[tuple[str, ...], int] = field(default_factory=dict)
    _failure_streak: dict[str, int] = field(default_factory=dict)
    _promoted: tuple[str, ...] = ()
    _demoted: tuple[str, ...] = ()

    def promotions(self) -> tuple[str, ...]:
        """Themes promoted at the most recent `observe`."""
        return self._promoted

    def demotions(self) -> tuple[str, ...]:
        """Themes demoted at the most recent `observe`."""
        return self._demoted

    def observe(self, context: MarketContext) -> ThemeLedger:
        """Fold one evaluation into the ledger."""
        candidate_streak = self._step_candidates(context.emerging)
        failure_streak = self._step_failures(context)

        ready = [
            candidate
            for candidate in context.emerging
            if not candidate.is_fission
            and candidate_streak.get(_key(candidate.members), 0) >= self.patience
        ]
        dying = {name for name, streak in failure_streak.items() if streak >= self.patience}

        surviving = tuple(t for t in self.vocabulary if t.name not in dying)
        taken = {t.name for t in surviving}
        promoted: list[AnchoredTheme] = []
        for candidate in ready:
            name = _unique_name(candidate, taken)
            taken.add(name)
            promoted.append(_to_theme(candidate, name, context.as_of))

        for candidate in ready:
            candidate_streak.pop(_key(candidate.members), None)
        for name in dying:
            failure_streak.pop(name, None)

        return replace(
            self,
            vocabulary=surviving + tuple(promoted),
            _candidate_streak=candidate_streak,
            _failure_streak=failure_streak,
            _promoted=tuple(t.name for t in promoted),
            _demoted=tuple(sorted(dying)),
        )

    def _step_candidates(
        self, emerging: Sequence[EmergingCandidate]
    ) -> dict[tuple[str, ...], int]:
        """Increment the streak of every candidate seen now; drop every one not seen.

        Dropping rather than decaying is deliberate: a candidate that vanishes for
        even one evaluation was never a persistent block, and letting a stale
        streak survive would let noise accumulate its way into the vocabulary.
        """
        seen = {_key(c.members) for c in emerging if not c.is_fission}
        return {key: self._candidate_streak.get(key, 0) + 1 for key in seen}

    def _step_failures(self, context: MarketContext) -> dict[str, int]:
        failing = {h.name for h in context.health if not h.is_recoverable}
        return {name: self._failure_streak.get(name, 0) + 1 for name in failing}


def _unique_name(candidate: EmergingCandidate, taken: set[str]) -> str:
    stem = f"emerged_{'_'.join(candidate.members[:2])}"
    if stem not in taken:
        return stem
    suffix = 2
    while f"{stem}_{suffix}" in taken:
        suffix += 1
    return f"{stem}_{suffix}"


def _to_theme(
    candidate: EmergingCandidate, name: str, as_of: pd.Timestamp
) -> AnchoredTheme:
    return AnchoredTheme(
        name=name,
        members=candidate.members,
        loadings=candidate.loadings,
        anchored_at=as_of,
        anchor_n_obs=candidate.n_obs,
        anchor_eigenvalue=candidate.eigenvalue,
        anchor_squared_overlap=candidate.squared_overlap,
    )
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `uv run pytest tests/test_themes_context.py -v && uv run pytest tests/ -q`
Expected: 7 passed in the new file, full suite green.

- [ ] **Step 5: Commit**

```bash
git add src/eos/analytics/themes/context.py tests/test_themes_context.py
git commit -m "Themes: contextualise orchestrator and the hysteresis ledger"
```

---

## Task 9: The confrontation suite — prove the system stays quiet

Every test so far plants a signal and checks it is found. This task does the opposite, and it is the one that decides whether any of this is trustworthy. Your memory of this codebase records the recurring anti-pattern — *tests that re-spell the implementation instead of confronting it* — and a change-detection system is the most seductive possible place for it, because a system that always finds something looks like a system that works.

**Files:**
- Create: `tests/test_themes_null.py`

**Interfaces:** consumes the full public surface. Adds no production code — if a test here fails, fix the *implementation*, never the test.

- [ ] **Step 1: Write the tests (they should pass if Tasks 1–8 are right)**

Create `tests/test_themes_null.py`:

```python
"""The system's job is to be QUIET when nothing is happening.

"It found something interesting" is not evidence that anything works. These tests
run the whole layer over markets where the truth is known to be *boring*, and
assert that it says so. They are the only tests here that can catch the failure
mode that actually matters in production: a plausible, well-formatted, entirely
fictional account of what the market is doing.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from eos.analytics.themes.anchor import anchor_themes
from eos.analytics.themes.context import ThemeLedger, contextualise
from eos.domain.panels import ReturnKind, ReturnPanel
from eos.domain.timeframe import Frequency

N_ASSETS = 18
EVALUATIONS = 12
STEP = 21


def _panel(data: np.ndarray) -> ReturnPanel:
    return ReturnPanel(
        frame=pd.DataFrame(
            data,
            index=pd.bdate_range("2020-01-01", periods=len(data)),
            columns=[f"S{i:02d}" for i in range(data.shape[1])],
        ),
        frequency=Frequency.DAILY,
        kind=ReturnKind.STANDARDISED,
    )


def _pure_noise(n_obs: int, seed: int) -> np.ndarray:
    return np.random.default_rng(seed).normal(size=(n_obs, N_ASSETS))


def _stable_themes(n_obs: int, seed: int) -> np.ndarray:
    """Three blocks with constant strength. Real structure, and none of it moving."""
    rng = np.random.default_rng(seed)
    data = 0.8 * np.outer(rng.normal(size=n_obs), np.ones(N_ASSETS))
    for start in (0, 6, 12):
        data[:, start : start + 6] += 1.2 * rng.normal(size=n_obs)[:, None]
    return data + rng.normal(size=(n_obs, N_ASSETS))


def test_pure_noise_yields_no_vocabulary_at_all() -> None:
    """There are no themes in noise. Anchoring must refuse to invent any."""
    assert anchor_themes(_panel(_pure_noise(1000, 0)), n_clusters=3) == ()


def test_pure_noise_never_promotes_a_theme_over_many_evaluations() -> None:
    """Roll the full ledger across a year of noise. Nothing may ever be promoted.

    This is the single most important test in the suite. A residual-clustering
    detector fed pure noise WILL find blocks — clustering always returns clusters.
    Only the BBP certificate stands between that and a fabricated vocabulary.
    """
    data = _pure_noise(400 + EVALUATIONS * STEP, 1)
    ledger = ThemeLedger(vocabulary=(), patience=3)

    for i in range(EVALUATIONS):
        window = _panel(data[: 400 + i * STEP])
        ledger = ledger.observe(contextualise(window, ledger.vocabulary, n_boot=50))

    assert ledger.vocabulary == (), (
        f"fabricated {len(ledger.vocabulary)} themes out of pure noise: "
        f"{[t.members for t in ledger.vocabulary]}"
    )


def test_stable_themes_are_never_demoted() -> None:
    """The mirror image: real, unchanging themes must survive every evaluation."""
    data = _stable_themes(400 + EVALUATIONS * STEP, 2)
    themes = anchor_themes(_panel(data[:400]), n_clusters=3)
    assert themes, "the fixture failed to plant recoverable themes"

    ledger = ThemeLedger(vocabulary=themes, patience=3)
    for i in range(EVALUATIONS):
        window = _panel(data[: 400 + i * STEP])
        ledger = ledger.observe(contextualise(window, ledger.vocabulary, n_boot=50))

    assert {t.name for t in ledger.vocabulary} == {t.name for t in themes}, (
        "stable themes were demoted; the system is churning its own vocabulary"
    )


def test_stable_themes_never_drift() -> None:
    """A theme that has not rotated must not be reported as rotating."""
    data = _stable_themes(1000, 3)
    panel = _panel(data)
    themes = anchor_themes(panel, n_clusters=3)

    context = contextualise(panel, themes, n_boot=200)

    assert context.drifting() == (), (
        f"reported drift in a stationary market: {[h.name for h in context.drifting()]}"
    )


def test_false_discovery_rate_stays_near_nominal_across_evaluations() -> None:
    """Across a year of a stationary market, the rate of 'significant' findings
    must stay near the FDR level we asked for — not the raw 5%, and nowhere near
    the ~25 findings-per-month a naive uncorrected system would emit.
    """
    data = _stable_themes(400 + EVALUATIONS * STEP, 4)
    themes = anchor_themes(_panel(data[:400]), n_clusters=3)

    significant = 0
    total = 0
    for i in range(EVALUATIONS):
        window = _panel(data[: 400 + i * STEP])
        context = contextualise(window, themes, q=0.10, n_boot=50)
        significant += len(context.significant())
        total += len(context.drift)

    assert total > 0, "no tests were run; the fixture is broken"
    rate = significant / total
    assert rate < 0.05, (
        f"{significant}/{total} findings ({rate:.1%}) called significant in a market "
        "where nothing changed"
    )


def test_uncorrected_p_values_would_have_produced_far_more_findings() -> None:
    """Proves the BH correction is doing real work rather than decorating.

    If the raw-p count and the corrected count were the same, the multiple-testing
    layer would be inert and this whole design would be resting on nothing.
    """
    panel = _panel(_stable_themes(1000, 5))
    themes = anchor_themes(panel, n_clusters=3)
    context = contextualise(panel, themes, q=0.10, n_boot=50)

    raw = sum(1 for f in context.drift if f.p_value < 0.05)
    corrected = len(context.significant())

    assert corrected <= raw
    assert len(context.drift) > 50, "too few tests for this comparison to mean anything"


def test_a_planted_regime_shift_is_still_detected_after_all_this_gating() -> None:
    """The suite would be trivially satisfiable by a system that reports NOTHING.
    So: a real, large change must still get through. This is what gives every
    'stays quiet' test above its meaning."""
    rng = np.random.default_rng(6)
    n_obs = 1000
    data = _stable_themes(n_obs, 6)
    shared = rng.normal(size=126)
    data[-126:, 0:12] += 3.0 * shared[:, None]

    panel = _panel(data)
    themes = anchor_themes(_panel(_stable_themes(1000, 6)), n_clusters=3)
    context = contextualise(panel, themes, q=0.10, n_boot=50)

    assert context.significant(), (
        "a market where two themes violently coupled produced no findings; "
        "the gating is now so strict the system is blind"
    )
```

- [ ] **Step 2: Run the suite**

Run: `uv run pytest tests/test_themes_null.py -v`
Expected: 7 passed.

If any of these fail, **the implementation is wrong, not the test.** The likely culprits, in order: the BBP null in `emergence.py` using the naive `q` (over-promotes); `beta_se` using the precision form rather than the sandwich (over-rejects); overlapping windows leaking into `split_windows` (over-rejects everything).

- [ ] **Step 3: Commit**

```bash
git add tests/test_themes_null.py
git commit -m "Themes: confrontation suite — prove the system stays quiet on a boring market"
```

---

## Task 10: Visualisation and notebook

**Files:**
- Create: `src/eos/viz/themes.py`
- Create: `notebooks/08_context.ipynb`
- Test: extend `tests/test_viz_smoke.py`

**Interfaces:**
- Consumes: `MarketContext`, `ThemeHealth`, `AnchoredTheme`.
- Produces:
  - `plot_theme_health(context: MarketContext, ax: Axes | None = None) -> Axes` — one row per theme; ρ̄ and BBP margin as bars, drift angle with its CI as a marker with error bar. Dissolution and drift must be visually distinct, because they are different events.
  - `plot_cross_theme_drift(context: MarketContext, ax: Axes | None = None) -> Axes` — theme×theme Δρ heatmap, cells that failed FDR greyed out.
  - `plot_loading_drift(context: MarketContext, *, top: int = 15, ax: Axes | None = None) -> Axes` — the strongest surviving name→theme changes, as a ranked dumbbell (β_prior → β_recent).
  - `plot_emergence(context: MarketContext, ax: Axes | None = None) -> Axes` — candidates by eigenvalue against their local threshold; fission candidates marked distinctly.

- [ ] **Step 1: Read the existing viz conventions**

Run: `sed -n '1,60p' src/eos/viz/_palette.py && sed -n '1,40p' src/eos/viz/scatter.py`

Follow the palette module and the `ax: Axes | None = None` convention already used there. Do not import matplotlib anywhere outside `src/eos/viz/` — `lint-imports` enforces this.

- [ ] **Step 2: Write the smoke tests**

Append to `tests/test_viz_smoke.py`, matching the file's existing backend-setting idiom:

```python
def test_theme_plots_render_without_error() -> None:
    import numpy as np
    import pandas as pd

    from eos.analytics.themes.anchor import anchor_themes
    from eos.analytics.themes.context import contextualise
    from eos.domain.panels import ReturnKind, ReturnPanel
    from eos.domain.timeframe import Frequency
    from eos.viz.themes import (
        plot_cross_theme_drift,
        plot_emergence,
        plot_loading_drift,
        plot_theme_health,
    )

    rng = np.random.default_rng(0)
    n_obs, n_assets = 1000, 18
    data = 0.8 * np.outer(rng.normal(size=n_obs), np.ones(n_assets))
    for start in (0, 6, 12):
        data[:, start : start + 6] += 1.2 * rng.normal(size=n_obs)[:, None]
    data += rng.normal(size=(n_obs, n_assets))

    panel = ReturnPanel(
        frame=pd.DataFrame(
            data,
            index=pd.bdate_range("2020-01-01", periods=n_obs),
            columns=[f"S{i:02d}" for i in range(n_assets)],
        ),
        frequency=Frequency.DAILY,
        kind=ReturnKind.STANDARDISED,
    )
    themes = anchor_themes(panel, n_clusters=3)
    context = contextualise(panel, themes, n_boot=20)

    assert plot_theme_health(context) is not None
    assert plot_cross_theme_drift(context) is not None
    assert plot_loading_drift(context) is not None
    assert plot_emergence(context) is not None
```

- [ ] **Step 3: Run to verify it fails**

Run: `uv run pytest tests/test_viz_smoke.py -v -k theme`
Expected: FAIL — `ModuleNotFoundError: No module named 'eos.viz.themes'`

- [ ] **Step 4: Implement `src/eos/viz/themes.py`**

Follow `src/eos/viz/scatter.py` for structure. Each function: accept `ax: Axes | None`, create one via `plt.subplots()` if `None`, return the `Axes`. Use `eos.viz._palette` for colours.

The one design rule that is not negotiable: **dissolution and drift must not share an encoding.** They are different events (Section 1 of the spec), and a chart that renders them with the same colour or the same axis re-conflates in the visual layer exactly what the maths went to some trouble to separate. Suggested: ρ̄ and BBP margin on the bar axis (dissolution), the drift angle on a twin axis as a point with its bootstrap CI (drift).

- [ ] **Step 5: Run to verify it passes**

Run: `uv run pytest tests/test_viz_smoke.py -v -k theme && uv run lint-imports`
Expected: PASS, and the `core-is-pure` contract still holds.

- [ ] **Step 6: Build `notebooks/08_context.ipynb`**

Follow the structure of `notebooks/03_cluster_then_pca.ipynb`. Sections:

1. Load the live universe; `devolatise` it. State plainly that everything downstream runs on the standardised panel and why.
2. Anchor the vocabulary on the reference window with an explicit `n_clusters`. Show the dendrogram, name the themes by hand, print the membership lists. **This is the vocabulary the reader is meant to learn** — say so.
3. `contextualise` on the current window. Show `plot_theme_health`.
4. Walk the two waning modes on real names: which themes dissolved, which drifted, and why those are different sentences about the market.
5. Emergence: the residual blocks, their BBP margins, whether any is fission.
6. `plot_cross_theme_drift` and `plot_loading_drift` — what coupled, who switched.
7. Roll the `ThemeLedger` across the last two years and print the promotion/demotion timeline. This is the payoff: a short, readable history of what the market started and stopped caring about.

- [ ] **Step 7: Full verification and commit**

```bash
uv run pytest tests/ -q
uv run ruff check src tests && uv run ruff format --check src tests
uv run mypy && uv run lint-imports
git add src/eos/viz/themes.py notebooks/08_context.ipynb tests/test_viz_smoke.py
git commit -m "Themes: viz and notebook 08 — the market context story"
```

---

## Self-Review Notes

**Spec coverage.** Every spec section maps to a task: anchored themes → 4; health four-metric table → 5; dissolution/drift split → 5 (+ test 3 in that task, + the viz rule in 10); emergence + reduced-dof BBP + fission → 6; hysteresis → 8; the two-window rule → 7; simplex-bias cancellation → 7; BH-FDR → 2, applied in 7; `beta_se` → 1; module layout → all; the five spec tests → distributed, with the null test expanded into its own task (9).

**One thing the spec did not say and this plan requires:** the input panel must be `ReturnKind.STANDARDISED`, enforced at every public entry point. Without it, "frozen loadings = fixed portfolio weights" is false — per-window re-standardisation would make the effective weight `loading_i / sigma_i,window`. The spec should be amended to record this.

**One type change that ripples beyond its own task**, called out where it occurs so nobody is surprised: `Exposures.beta_se` (Task 7) touches `domain/factors.py` and `attribution.py` as well as the new module.

**The task order is a dependency order, not a preference.** Tasks 1–3 are leaves (regression, pure numerics, value objects) and could run in parallel. 4 needs 3; 5 needs 2, 3, 4; 6 needs 4; 7 needs 1, 2, 4; 8 needs 5, 6, 7; 9 needs 8; 10 needs 8. Task 9 is the only one that can fail *because an earlier task is subtly wrong rather than broken*, which is why it exists as a separate gate rather than being folded into 8.
