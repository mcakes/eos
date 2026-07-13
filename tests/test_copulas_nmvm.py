"""Tests for eos.analytics.copulas.nmvm — MVMixingDistribution + NMVMCopula."""
from __future__ import annotations

import numpy as np
import pytest
from scipy.stats import norm

from eos.analytics.copulas.nmvm import MVMixingDistribution
from eos.analytics.evaluation.diagnostics_density import model_joint_exceedance


def _default_mixing() -> MVMixingDistribution:
    return MVMixingDistribution(
        w_values=np.array([0.3, 1.0, 3.0]),
        pi_values=np.array([0.2, 0.7, 0.1]),
    )


class TestMVMixingDistribution:
    def test_valid_m3_construction(self) -> None:
        m = _default_mixing()
        assert m.m == 3
        assert np.allclose(m.w_values, [0.3, 1.0, 3.0])
        assert np.allclose(m.pi_values, [0.2, 0.7, 0.1])

    @pytest.mark.parametrize("m_size", [2, 3, 4])
    def test_valid_construction_at_all_m(self, m_size: int) -> None:
        w = np.array([0.5, 1.0, 2.0, 4.0][:m_size])
        pi = np.full(m_size, 1.0 / m_size)
        mix = MVMixingDistribution(w_values=w, pi_values=pi)
        assert mix.m == m_size

    def test_rejects_m_lt_2(self) -> None:
        with pytest.raises(ValueError, match="m"):
            MVMixingDistribution(
                w_values=np.array([1.0]), pi_values=np.array([1.0]),
            )

    def test_rejects_m_gt_4(self) -> None:
        with pytest.raises(ValueError, match="m"):
            MVMixingDistribution(
                w_values=np.array([0.5, 1.0, 2.0, 3.0, 5.0]),
                pi_values=np.full(5, 0.2),
            )

    def test_rejects_shape_mismatch(self) -> None:
        with pytest.raises(ValueError, match="shape"):
            MVMixingDistribution(
                w_values=np.array([0.3, 1.0, 3.0]),
                pi_values=np.array([0.5, 0.5]),
            )

    def test_rejects_nonpositive_w(self) -> None:
        with pytest.raises(ValueError, match="w_values"):
            MVMixingDistribution(
                w_values=np.array([0.0, 1.0, 3.0]),
                pi_values=np.array([0.2, 0.7, 0.1]),
            )

    def test_rejects_negative_w(self) -> None:
        with pytest.raises(ValueError, match="w_values"):
            MVMixingDistribution(
                w_values=np.array([-0.5, 1.0, 3.0]),
                pi_values=np.array([0.2, 0.7, 0.1]),
            )

    def test_rejects_nonpositive_pi(self) -> None:
        with pytest.raises(ValueError, match="pi_values"):
            MVMixingDistribution(
                w_values=np.array([0.3, 1.0, 3.0]),
                pi_values=np.array([0.0, 0.9, 0.1]),
            )

    def test_rejects_pi_not_summing_to_one(self) -> None:
        with pytest.raises(ValueError, match="sum"):
            MVMixingDistribution(
                w_values=np.array([0.3, 1.0, 3.0]),
                pi_values=np.array([0.2, 0.7, 0.2]),  # sums to 1.1
            )

    def test_rejects_no_pinned_one(self) -> None:
        with pytest.raises(ValueError, match="pinned"):
            MVMixingDistribution(
                w_values=np.array([0.3, 0.9, 3.0]),  # no 1.0
                pi_values=np.array([0.2, 0.7, 0.1]),
            )

    def test_rejects_two_pinned_ones(self) -> None:
        with pytest.raises(ValueError, match="pinned"):
            MVMixingDistribution(
                w_values=np.array([1.0, 1.0, 3.0]),
                pi_values=np.array([0.2, 0.7, 0.1]),
            )

    def test_expected_w(self) -> None:
        m = _default_mixing()
        # 0.2 * 0.3 + 0.7 * 1.0 + 0.1 * 3.0 = 0.06 + 0.7 + 0.3 = 1.06
        assert m.expected_w() == pytest.approx(1.06)

    def test_variance_w(self) -> None:
        m = _default_mixing()
        mu = 1.06
        expected = (
            0.2 * (0.3 - mu) ** 2
            + 0.7 * (1.0 - mu) ** 2
            + 0.1 * (3.0 - mu) ** 2
        )
        assert m.variance_w() == pytest.approx(expected)

    def test_signature_is_hashable_and_stable(self) -> None:
        m1 = _default_mixing()
        m2 = _default_mixing()
        assert hash(m1.signature()) == hash(m2.signature())
        # Usable as a dict key:
        d = {m1.signature(): "ok"}
        assert d[m2.signature()] == "ok"


import warnings

from eos.analytics.copulas.nmvm import NMVMCopula


class TestNmvmCopulaConstruction:
    def test_valid_d2(self) -> None:
        c = NMVMCopula(
            correlation=np.array([[1.0, 0.4], [0.4, 1.0]]),
            gamma=np.array([-0.5, -0.3]),
            mixing=_default_mixing(),
        )
        assert c.d == 2
        assert c.gamma_mode == "vector"

    def test_valid_d3(self) -> None:
        rho = np.array([
            [1.0, 0.4, 0.2],
            [0.4, 1.0, 0.3],
            [0.2, 0.3, 1.0],
        ])
        c = NMVMCopula(
            correlation=rho, gamma=np.array([-0.5, -0.3, -0.4]),
            mixing=_default_mixing(),
        )
        assert c.d == 3

    def test_rejects_gamma_shape_mismatch(self) -> None:
        with pytest.raises(ValueError, match="gamma"):
            NMVMCopula(
                correlation=np.array([[1.0, 0.4], [0.4, 1.0]]),
                gamma=np.array([-0.5, -0.3, -0.2]),
                mixing=_default_mixing(),
            )

    def test_rejects_2d_gamma(self) -> None:
        with pytest.raises(ValueError, match="gamma"):
            NMVMCopula(
                correlation=np.array([[1.0, 0.4], [0.4, 1.0]]),
                gamma=np.zeros((2, 2)),
                mixing=_default_mixing(),
            )

    def test_rejects_non_unit_diagonal(self) -> None:
        with pytest.raises(ValueError, match="diagonal"):
            NMVMCopula(
                correlation=np.array([[2.0, 0.4], [0.4, 1.0]]),
                gamma=np.array([-0.5, -0.3]),
                mixing=_default_mixing(),
            )

    def test_rejects_non_symmetric(self) -> None:
        with pytest.raises(ValueError, match="symmetric"):
            NMVMCopula(
                correlation=np.array([[1.0, 0.4], [0.5, 1.0]]),
                gamma=np.array([-0.5, -0.3]),
                mixing=_default_mixing(),
            )

    def test_rejects_non_pd(self) -> None:
        # d=3: ρ12=ρ13=0.9, ρ23=−0.9 violates the triangle inequality
        # (eigenvalues include −0.8) so it is not positive-definite.
        rho = np.array([
            [1.0, 0.9, 0.9],
            [0.9, 1.0, -0.9],
            [0.9, -0.9, 1.0],
        ])
        with pytest.raises(ValueError, match=r"positive[- ]definite"):
            NMVMCopula(
                correlation=rho, gamma=np.array([-0.5, -0.3, -0.4]),
                mixing=_default_mixing(),
            )

    def test_scalar_mode_with_unequal_gamma_warns(self) -> None:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            NMVMCopula(
                correlation=np.array([[1.0, 0.4], [0.4, 1.0]]),
                gamma=np.array([-0.5, -0.3]),
                mixing=_default_mixing(),
                gamma_mode="scalar",
            )
            assert any("scalar" in str(w.message).lower() for w in caught)


class TestNmvmCopulaSample:
    def _copula_d2(self) -> NMVMCopula:
        return NMVMCopula(
            correlation=np.array([[1.0, 0.4], [0.4, 1.0]]),
            gamma=np.array([-0.5, -0.3]),
            mixing=_default_mixing(),
        )

    def test_shape_and_range(self) -> None:
        c = self._copula_d2()
        rng = np.random.default_rng(0)
        u = c.sample(500, rng)
        assert u.shape == (500, 2)
        assert ((u > 0) & (u < 1)).all()

    def test_reproducibility(self) -> None:
        c = self._copula_d2()
        u1 = c.sample(100, np.random.default_rng(42))
        u2 = c.sample(100, np.random.default_rng(42))
        np.testing.assert_array_equal(u1, u2)

    def test_sample_moments_match_analytic(self) -> None:
        """Independent oracle: empirical E[X] and Cov(X) match
        γ·E[W] and E[W]·Σ + Var(W)·γγᵀ (NMVM unconditional moments)."""
        from eos.analytics.copulas._pit import nmvm_ppf
        c = self._copula_d2()
        n = 1_000_000
        rng = np.random.default_rng(7)
        u = c.sample(n, rng)
        # Invert per leg to recover X.
        x = np.column_stack([
            nmvm_ppf(u[:, j], gamma_j=float(c.gamma[j]), mixing=c.mixing)
            for j in range(c.d)
        ])
        emp_mean = x.mean(axis=0)
        emp_cov = np.cov(x, rowvar=False)
        ew = c.mixing.expected_w()
        vw = c.mixing.variance_w()
        expected_mean = c.gamma * ew
        expected_cov = ew * c.correlation + vw * np.outer(c.gamma, c.gamma)
        np.testing.assert_allclose(emp_mean, expected_mean, atol=0.01)
        np.testing.assert_allclose(emp_cov, expected_cov, atol=0.05)


from scipy.special import logsumexp
from scipy.stats import multivariate_normal


def _naive_nmvm_copula_logpdf(u: np.ndarray, copula: NMVMCopula) -> float:
    """Independent oracle: scalar loop with scipy.stats.multivariate_normal."""
    from eos.analytics.copulas._pit import nmvm_ppf
    d = copula.d
    m = copula.mixing.m
    w = copula.mixing.w_values
    pi = copula.mixing.pi_values
    gamma = copula.gamma
    rho = copula.correlation

    x = np.array([
        nmvm_ppf(np.array(u[j]), gamma_j=float(gamma[j]), mixing=copula.mixing)
        for j in range(d)
    ]).ravel()

    # Joint log-density via scipy mvn (different code path from production
    # Cholesky/Mahalanobis).
    log_terms = []
    for k in range(m):
        mvn = multivariate_normal(mean=gamma * w[k], cov=w[k] * rho)
        log_terms.append(np.log(pi[k]) + mvn.logpdf(x))
    log_fx = logsumexp(log_terms)

    # Per-leg marginal density.
    log_marg = 0.0
    for j in range(d):
        terms = []
        for k in range(m):
            mu_jk = gamma[j] * w[k]
            sigma_jk = np.sqrt(w[k])
            terms.append(np.log(pi[k]) + norm.logpdf(x[j], loc=mu_jk, scale=sigma_jk))
        log_marg += logsumexp(terms)
    return float(log_fx - log_marg)


class TestNmvmCopulaLogpdf:
    def _copula_d2(self) -> NMVMCopula:
        return NMVMCopula(
            correlation=np.array([[1.0, 0.4], [0.4, 1.0]]),
            gamma=np.array([-0.5, -0.3]),
            mixing=_default_mixing(),
        )

    def test_shape_scalar_input(self) -> None:
        c = self._copula_d2()
        result = c.logpdf(np.array([0.3, 0.6]))
        assert np.isscalar(result) or (isinstance(result, np.ndarray) and result.ndim == 0)

    def test_shape_batch_input(self) -> None:
        c = self._copula_d2()
        u = np.array([[0.3, 0.6], [0.5, 0.5], [0.1, 0.2]])
        result = c.logpdf(u)
        assert result.shape == (3,)

    def test_against_naive_oracle_d2(self) -> None:
        c = self._copula_d2()
        rng = np.random.default_rng(0)
        for _ in range(10):
            u = rng.uniform(0.05, 0.95, size=2)
            got = float(c.logpdf(u))
            expected = _naive_nmvm_copula_logpdf(u, c)
            assert got == pytest.approx(expected, abs=1e-6)

    def test_against_naive_oracle_d3(self) -> None:
        rho = np.array([
            [1.0, 0.4, 0.2],
            [0.4, 1.0, 0.3],
            [0.2, 0.3, 1.0],
        ])
        c = NMVMCopula(
            correlation=rho, gamma=np.array([-0.5, -0.3, -0.4]),
            mixing=_default_mixing(),
        )
        rng = np.random.default_rng(0)
        for _ in range(5):
            u = rng.uniform(0.1, 0.9, size=3)
            got = float(c.logpdf(u))
            expected = _naive_nmvm_copula_logpdf(u, c)
            assert got == pytest.approx(expected, abs=1e-5)

    def test_gaussian_collapse_limit(self) -> None:
        from eos.analytics.copulas.gaussian import GaussianCopula
        eps = 1e-7
        mix = MVMixingDistribution(
            w_values=np.array([0.3, 1.0, 3.0]),
            pi_values=np.array([eps, 1.0 - 2 * eps, eps]),
        )
        c_nmvm = NMVMCopula(
            correlation=np.array([[1.0, 0.5], [0.5, 1.0]]),
            gamma=np.array([0.0, 0.0]),
            mixing=mix,
        )
        c_gauss = GaussianCopula(rho=0.5)
        for u_val in [0.2, 0.5, 0.8]:
            for v_val in [0.3, 0.6]:
                got = float(c_nmvm.logpdf(np.array([u_val, v_val])))
                expected = c_gauss.logpdf_uv(u_val, v_val)
                assert got == pytest.approx(expected, abs=1e-3)


class TestNmvmCopulaBivariateSurface:
    def _c_d2(self) -> NMVMCopula:
        return NMVMCopula(
            correlation=np.array([[1.0, 0.4], [0.4, 1.0]]),
            gamma=np.array([-0.5, -0.3]),
            mixing=_default_mixing(),
        )

    def test_from_bivariate_builds_correct_matrix(self) -> None:
        from eos.analytics.copulas.base import BivariateCopula
        c = NMVMCopula.from_bivariate(
            rho=0.6,
            gamma=np.array([-0.4, -0.4]),
            mixing=_default_mixing(),
        )
        np.testing.assert_allclose(
            c.correlation, np.array([[1.0, 0.6], [0.6, 1.0]]),
        )
        assert c.d == 2
        # Regression guard: NMVMCopula at d=2 satisfies the Protocol.
        assert isinstance(c, BivariateCopula)

    def test_logpdf_uv_matches_batch_logpdf(self) -> None:
        c = self._c_d2()
        scalar = c.logpdf_uv(0.3, 0.6)
        batch = float(c.logpdf(np.array([0.3, 0.6])))
        assert scalar == pytest.approx(batch, abs=1e-12)

    def test_logpdf_uv_raises_at_d3(self) -> None:
        rho = np.eye(3)
        c = NMVMCopula(
            correlation=rho, gamma=np.array([0.0, 0.0, 0.0]),
            mixing=_default_mixing(),
        )
        with pytest.raises(ValueError, match="d=2"):
            c.logpdf_uv(0.3, 0.6)

    def test_tail_dependence_raises_at_d3(self) -> None:
        rho = np.eye(3)
        c = NMVMCopula(
            correlation=rho, gamma=np.array([0.0, 0.0, 0.0]),
            mixing=_default_mixing(),
        )
        with pytest.raises(ValueError, match="d=2"):
            c.lower_tail_dependence()
        with pytest.raises(ValueError, match="d=2"):
            c.upper_tail_dependence()

    def test_tail_dependence_is_zero_by_construction(self) -> None:
        """A finite mixture of Gaussians has Gaussian tails, so λ = 0 — always,
        for any (rho, gamma, mixing). Not an estimate; a consequence of the
        model. `tests/test_copulas_tail_dependence.py` derives it from the
        density independently.
        """
        c = self._c_d2()
        assert c.lower_tail_dependence() == 0.0
        assert c.upper_tail_dependence() == 0.0

    def test_joint_exceedance_grows_with_w_high(self) -> None:
        """The property the old `test_tail_dep_grows_with_w_high` was after, put
        where it actually lives.

        A heavier stress regime really does fatten the joint lower corner — but
        that shows up in the *finite-q* exceedance, not in λ (which is zero
        whatever w_high is). This is the correlation skew the NMVM exists to
        model, and it is the reason the old λ number looked meaningful.
        """
        def _exceedance(w_high: float) -> float:
            mix = MVMixingDistribution(
                w_values=np.array([0.3, 1.0, w_high]),
                pi_values=np.array([0.2, 0.7, 0.1]),
            )
            c = NMVMCopula(
                correlation=np.array([[1.0, 0.4], [0.4, 1.0]]),
                gamma=np.array([-0.5, -0.3]),
                mixing=mix,
            )
            curve = model_joint_exceedance(c, quantiles=np.array([0.01]))
            return float(curve["lambda_lower"].iloc[0])

        # Deterministic quadrature, so this can be strict — no MC noise slack.
        assert _exceedance(2.0) < _exceedance(5.0) < _exceedance(10.0)


def test_public_exports_from_copulas_package() -> None:
    from eos.analytics.copulas import (
        MVMixingDistribution as MVM_pkg,
    )
    from eos.analytics.copulas import (
        NMVMCopula as NMVMCopula_pkg,
    )
    from eos.analytics.copulas import (
        NMVMStaticFit as NMVMStaticFit_pkg,
    )
    from eos.analytics.copulas import (
        fit_nmvm_static as fit_pkg,
    )

    # Sanity: each is the same object as imported from .nmvm.
    from eos.analytics.copulas import nmvm as nmvm_mod
    assert MVM_pkg is nmvm_mod.MVMixingDistribution
    assert NMVMCopula_pkg is nmvm_mod.NMVMCopula
    assert NMVMStaticFit_pkg is nmvm_mod.NMVMStaticFit
    assert fit_pkg is nmvm_mod.fit_nmvm_static
