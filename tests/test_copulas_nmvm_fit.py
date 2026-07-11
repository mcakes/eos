"""Tests for the NMVM fitter, including the hyperspherical Cholesky helpers."""
from __future__ import annotations

import numpy as np
import pytest

from eos.analytics.copulas.nmvm import (
    MVMixingDistribution,
    NMVMCopula,
    NMVMStaticFit,
    _angles_to_correlation,
    _correlation_to_angles,
    fit_nmvm_static,
)


def _default_mixing() -> MVMixingDistribution:
    return MVMixingDistribution(
        w_values=np.array([0.3, 1.0, 3.0]),
        pi_values=np.array([0.2, 0.7, 0.1]),
    )


class TestHypersphericalCholesky:
    @pytest.mark.parametrize("d", [2, 3, 4])
    def test_n_angles_is_d_choose_2(self, d: int) -> None:
        # d(d-1)/2 angles.
        angles = np.full(d * (d - 1) // 2, 0.1)
        rho = _angles_to_correlation(angles, d)
        assert rho.shape == (d, d)

    @pytest.mark.parametrize("d", [2, 3, 4])
    def test_angles_to_correlation_is_pd_and_unit_diag(self, d: int) -> None:
        rng = np.random.default_rng(0)
        angles = rng.uniform(-1.4, 1.4, size=d * (d - 1) // 2)
        rho = _angles_to_correlation(angles, d)
        np.testing.assert_allclose(np.diag(rho), 1.0, atol=1e-12)
        np.testing.assert_allclose(rho, rho.T, atol=1e-12)
        # PD via cholesky.
        np.linalg.cholesky(rho)

    @pytest.mark.parametrize("d", [2, 3, 4])
    def test_round_trip(self, d: int) -> None:
        rng = np.random.default_rng(0)
        # Start from a random PD correlation matrix.
        n_angles = d * (d - 1) // 2
        original_angles = rng.uniform(-1.0, 1.0, size=n_angles)
        rho = _angles_to_correlation(original_angles, d)
        recovered_angles = _correlation_to_angles(rho)
        rho_back = _angles_to_correlation(recovered_angles, d)
        np.testing.assert_allclose(rho, rho_back, atol=1e-10)

    def test_d2_rho_equals_sin_angle(self) -> None:
        for angle in [-1.0, -0.3, 0.0, 0.3, 1.0]:
            rho = _angles_to_correlation(np.array([angle]), 2)
            assert rho[0, 1] == pytest.approx(np.sin(angle), abs=1e-12)


class TestFitNmvmStatic:
    def _sample_pit(
        self, c: NMVMCopula, n: int, seed: int,
    ) -> np.ndarray:
        return c.sample(n, np.random.default_rng(seed))

    def test_parameter_recovery_d2_vector(self) -> None:
        true_c = NMVMCopula.from_bivariate(
            rho=0.4, gamma=np.array([-0.5, -0.4]),
            mixing=_default_mixing(),
        )
        # n=8000: at n=5000 seed=2 the sample MLE lands at gamma≈[-0.58,-0.58]
        # (verified by grid search) — genuine finite-sample variance, not a fitter
        # bug. n=8000 brings all three seeds within atol=0.1.
        for seed in [0, 1, 2]:
            pit = self._sample_pit(true_c, n=8000, seed=seed)
            fit = fit_nmvm_static(
                pit, mixing=_default_mixing(), gamma_mode="vector",
            )
            assert fit.converged
            assert fit.copula.correlation[0, 1] == pytest.approx(0.4, abs=0.05)
            np.testing.assert_allclose(
                fit.copula.gamma, [-0.5, -0.4], atol=0.1,
            )

    def test_parameter_recovery_d3_vector(self) -> None:
        rho_true = np.array([
            [1.0, 0.3, 0.5],
            [0.3, 1.0, 0.2],
            [0.5, 0.2, 1.0],
        ])
        true_c = NMVMCopula(
            correlation=rho_true,
            gamma=np.array([-0.4, -0.3, -0.5]),
            mixing=_default_mixing(),
        )
        pit = self._sample_pit(true_c, n=8000, seed=0)
        fit = fit_nmvm_static(pit, mixing=_default_mixing())
        assert fit.converged
        off_diag_true = rho_true[np.triu_indices(3, k=1)]
        off_diag_got = fit.copula.correlation[np.triu_indices(3, k=1)]
        np.testing.assert_allclose(off_diag_got, off_diag_true, atol=0.1)
        np.testing.assert_allclose(fit.copula.gamma, [-0.4, -0.3, -0.5], atol=0.15)

    def test_parameter_recovery_d4_vector(self) -> None:
        rng = np.random.default_rng(0)
        L_true = np.tril(rng.uniform(-0.6, 0.6, size=(4, 4)))
        np.fill_diagonal(L_true, np.sqrt(1 - (L_true**2).sum(axis=1) + np.diag(L_true)**2))
        # Easier: use _angles_to_correlation to build a valid matrix.
        from eos.analytics.copulas.nmvm import _angles_to_correlation
        angles_true = rng.uniform(-0.8, 0.8, size=6)
        rho_true = _angles_to_correlation(angles_true, 4)
        true_c = NMVMCopula(
            correlation=rho_true,
            gamma=np.array([-0.4, -0.3, -0.5, -0.2]),
            mixing=_default_mixing(),
        )
        pit = self._sample_pit(true_c, n=12000, seed=0)
        fit = fit_nmvm_static(pit, mixing=_default_mixing())
        assert fit.converged
        off_diag_true = rho_true[np.triu_indices(4, k=1)]
        off_diag_got = fit.copula.correlation[np.triu_indices(4, k=1)]
        np.testing.assert_allclose(off_diag_got, off_diag_true, atol=0.15)
        np.testing.assert_allclose(
            fit.copula.gamma, [-0.4, -0.3, -0.5, -0.2], atol=0.2,
        )

    def test_gamma_mode_scalar_constraint(self) -> None:
        true_c = NMVMCopula.from_bivariate(
            rho=0.4, gamma=np.array([-0.4, -0.4]),
            mixing=_default_mixing(),
        )
        pit = self._sample_pit(true_c, n=4000, seed=0)
        fit = fit_nmvm_static(pit, mixing=_default_mixing(), gamma_mode="scalar")
        assert fit.copula.gamma[0] == fit.copula.gamma[1]  # bit-equal

    def test_pinned_mixing_identity(self) -> None:
        true_c = NMVMCopula.from_bivariate(
            rho=0.4, gamma=np.array([-0.5, -0.4]),
            mixing=_default_mixing(),
        )
        mixing_in = _default_mixing()
        pit = self._sample_pit(true_c, n=3000, seed=0)
        fit = fit_nmvm_static(pit, mixing=mixing_in)
        assert fit.copula.mixing is mixing_in

    def test_insufficient_observations_raises(self) -> None:
        pit = np.random.default_rng(0).uniform(0.01, 0.99, size=(20, 2))
        with pytest.raises(ValueError, match="n_obs"):
            fit_nmvm_static(pit, mixing=_default_mixing())

    def test_convergence_failure_degenerate_pit(self) -> None:
        u = np.linspace(0.05, 0.95, 200)
        pit = np.column_stack([u, u])  # u == v exactly
        with pytest.raises(RuntimeError):
            fit_nmvm_static(pit, mixing=_default_mixing())

    def test_gaussian_collapse_recovery(self) -> None:
        rng = np.random.default_rng(0)
        # Sample from a Gaussian copula directly.
        cov = np.array([[1.0, 0.5], [0.5, 1.0]])
        z = rng.multivariate_normal(np.zeros(2), cov, size=5000)
        from scipy.stats import norm
        u = norm.cdf(z)
        u = np.clip(u, 1e-6, 1 - 1e-6)
        fit = fit_nmvm_static(u, mixing=_default_mixing())
        assert fit.converged
        # atol=0.15: gamma identification is weak when true gamma=0 because the
        # 3-component mixing likelihood is not flat at gamma=0 for n=5000;
        # the true MLE for seed=0 is near -0.1. Tighter than d3 (0.15), wider
        # than d2 NMVM recovery (0.1) where gamma is truly non-zero and the
        # signal is much stronger.
        np.testing.assert_allclose(fit.copula.gamma, [0.0, 0.0], atol=0.15)
        assert fit.copula.correlation[0, 1] == pytest.approx(0.5, abs=0.06)

    def test_returns_NMVMStaticFit(self) -> None:
        true_c = NMVMCopula.from_bivariate(
            rho=0.4, gamma=np.array([-0.5, -0.4]),
            mixing=_default_mixing(),
        )
        pit = self._sample_pit(true_c, n=3000, seed=0)
        fit = fit_nmvm_static(pit, mixing=_default_mixing())
        assert isinstance(fit, NMVMStaticFit)
        assert fit.n_obs == 3000
        assert fit.n_params == 3  # 1 angle + 2 gamma (vector mode at d=2)
        assert fit.log_likelihood > 0  # roughly
