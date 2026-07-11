import numpy as np
from scipy.stats import norm

from eos.analytics.copulas._pit import psi_clayton, psi_gaussian, psi_skew_t


def test_psi_clayton_equals_psi_gaussian() -> None:
    # Spec: psi_clayton is the same generic linear-co-movement innovation
    # as psi_gaussian (z_a * z_b under standard-normal PIT).
    rng = np.random.default_rng(0)
    u = rng.uniform(0.05, 0.95, size=100)
    v = rng.uniform(0.05, 0.95, size=100)
    np.testing.assert_allclose(psi_clayton(u, v), psi_gaussian(u, v))


def test_psi_clayton_independent_oracle() -> None:
    # Independent oracle: hand-compute via scipy.stats.norm.ppf, no clamping
    # (the test inputs are already away from the boundary).
    rng = np.random.default_rng(1)
    u = rng.uniform(0.1, 0.9, size=50)
    v = rng.uniform(0.1, 0.9, size=50)
    expected = norm.ppf(u) * norm.ppf(v)
    np.testing.assert_allclose(psi_clayton(u, v), expected, rtol=1e-12)


def test_psi_skew_t_reduces_to_psi_student_t_when_alpha_zero() -> None:
    """When alpha = (0, 0), psi_skew_t should equal psi_student_t."""
    from eos.analytics.copulas._pit import psi_student_t
    rng = np.random.default_rng(0)
    u = rng.uniform(0.1, 0.9, size=20)
    v = rng.uniform(0.1, 0.9, size=20)
    df = 5.0
    expected = psi_student_t(u, v, df)
    actual = psi_skew_t(u, v, 0.0, 0.0, df)
    np.testing.assert_allclose(actual, expected, rtol=1e-3)
