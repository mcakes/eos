"""Tests for the NMVM additions to eos.analytics.copulas._pit."""
from __future__ import annotations

import numpy as np
from scipy.stats import norm

from eos.analytics.copulas._pit import psi_nmvm
from eos.analytics.copulas.nmvm import MVMixingDistribution


def _near_gaussian_mixing(eps: float = 1e-6) -> MVMixingDistribution:
    """A mixing distribution effectively concentrated on w=1."""
    return MVMixingDistribution(
        w_values=np.array([0.5, 1.0, 2.0]),
        pi_values=np.array([eps, 1.0 - 2 * eps, eps]),
    )


class TestPsiNmvm:
    def test_returns_array(self) -> None:
        mix = MVMixingDistribution(
            w_values=np.array([0.3, 1.0, 3.0]),
            pi_values=np.array([0.2, 0.7, 0.1]),
        )
        x = np.linspace(-3, 3, 11)
        result = psi_nmvm(x, gamma_j=-0.5, mixing=mix)
        assert result.shape == (11,)
        assert ((result >= 0) & (result <= 1)).all()

    def test_monotone_increasing(self) -> None:
        mix = MVMixingDistribution(
            w_values=np.array([0.3, 1.0, 3.0]),
            pi_values=np.array([0.2, 0.7, 0.1]),
        )
        x = np.linspace(-5, 5, 200)
        cdf = psi_nmvm(x, gamma_j=-0.3, mixing=mix)
        diffs = np.diff(cdf)
        assert (diffs > 0).all()

    def test_matches_gaussian_when_concentrated_gamma_zero(self) -> None:
        # γ_j = 0, π concentrated on w=1 → marginal ≈ standard normal CDF.
        mix = _near_gaussian_mixing(eps=1e-8)
        x = np.linspace(-3, 3, 7)
        got = psi_nmvm(x, gamma_j=0.0, mixing=mix)
        expected = norm.cdf(x)
        np.testing.assert_allclose(got, expected, atol=1e-6)

    def test_scalar_input_returns_scalar_shaped(self) -> None:
        mix = MVMixingDistribution(
            w_values=np.array([0.3, 1.0, 3.0]),
            pi_values=np.array([0.2, 0.7, 0.1]),
        )
        # Accept 0-d array or python float; return matching shape.
        result = psi_nmvm(np.array(0.5), gamma_j=0.1, mixing=mix)
        assert result.shape == ()


from eos.analytics.copulas._pit import _nmvm_marginal_ppf_spline, nmvm_ppf


class TestNmvmPpf:
    def _mix(self) -> MVMixingDistribution:
        return MVMixingDistribution(
            w_values=np.array([0.3, 1.0, 3.0]),
            pi_values=np.array([0.2, 0.7, 0.1]),
        )

    def test_round_trip(self) -> None:
        mix = self._mix()
        u = np.linspace(0.01, 0.99, 99)
        x = nmvm_ppf(u, gamma_j=-0.3, mixing=mix)
        u_back = psi_nmvm(x, gamma_j=-0.3, mixing=mix)
        np.testing.assert_allclose(u_back, u, atol=1e-5)

    def test_cache_reuse(self) -> None:
        _nmvm_marginal_ppf_spline.cache_clear()
        mix = self._mix()
        _ = nmvm_ppf(np.array([0.1, 0.5]), gamma_j=0.0, mixing=mix)
        info_after_first = _nmvm_marginal_ppf_spline.cache_info()
        _ = nmvm_ppf(np.array([0.2, 0.6]), gamma_j=0.0, mixing=mix)
        info_after_second = _nmvm_marginal_ppf_spline.cache_info()
        # Same (gamma_j, mixing.signature()) → cache hit on second call.
        assert info_after_second.hits == info_after_first.hits + 1
        assert info_after_second.misses == info_after_first.misses

    def test_cache_invalidated_on_gamma_change(self) -> None:
        _nmvm_marginal_ppf_spline.cache_clear()
        mix = self._mix()
        _ = nmvm_ppf(np.array([0.5]), gamma_j=0.0, mixing=mix)
        _ = nmvm_ppf(np.array([0.5]), gamma_j=-0.5, mixing=mix)
        # Two distinct cache misses.
        assert _nmvm_marginal_ppf_spline.cache_info().misses == 2
