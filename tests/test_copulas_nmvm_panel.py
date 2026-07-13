"""Tests for the NMVM subset-projection property and the d-asset panel fitter.

The projection property (Luján 2022 §4.2): the copula of a subvector of an
NMVM variable is again NMVM, with the same mixing, the subvector of γ, and the
principal submatrix of Σ. That makes `fit_nmvm_panel` + `subset` exact, and
makes the PD-repair step on the pairwise-assembly route unnecessary.
"""
from __future__ import annotations

import numpy as np
import pytest
from scipy.stats import spearmanr

from eos.analytics.copulas.nmvm import MVMixingDistribution, NMVMCopula
from eos.analytics.copulas.nmvm_multi import (
    NMVMPanelFit,
    assemble_3asset,
    fit_nmvm_panel,
)


def _mixing() -> MVMixingDistribution:
    return MVMixingDistribution(
        w_values=np.array([0.3, 1.0, 3.0]),
        pi_values=np.array([0.2, 0.7, 0.1]),
    )


_RHO_3 = np.array([
    [1.0, 0.3, 0.5],
    [0.3, 1.0, 0.2],
    [0.5, 0.2, 1.0],
])
_GAMMA_3 = np.array([-0.4, -0.3, -0.5])


def _parent(mixing: MVMixingDistribution | None = None) -> NMVMCopula:
    return NMVMCopula(
        correlation=_RHO_3, gamma=_GAMMA_3, mixing=mixing or _mixing(),
    )


def _lower_tail_frac(u: np.ndarray, q: float = 0.05) -> float:
    """Empirical λ_L proxy: P(U_1 ≤ q | U_0 ≤ q)."""
    cond = u[:, 0] <= q
    if not cond.any():
        return 0.0
    return float((cond & (u[:, 1] <= q)).sum()) / float(cond.sum())


class TestNMVMCopulaSubset:
    def test_takes_submatrix_and_subvector(self) -> None:
        sub = _parent().subset([0, 2])
        assert sub.d == 2
        np.testing.assert_allclose(
            sub.correlation, [[1.0, 0.5], [0.5, 1.0]],
        )
        np.testing.assert_allclose(sub.gamma, [-0.4, -0.5])

    def test_preserves_mixing_identity(self) -> None:
        mixing = _mixing()
        sub = _parent(mixing).subset([1, 2])
        # Identity, not just equality — NMVMJointFit enforces the same rule.
        assert sub.mixing is mixing

    def test_can_reorder_and_drop(self) -> None:
        sub = _parent().subset([2, 0])
        np.testing.assert_allclose(sub.gamma, [-0.5, -0.4])
        # ρ is symmetric so the off-diagonal is unchanged by the swap...
        assert sub.correlation[0, 1] == pytest.approx(0.5)
        # ...but the leg order follows `indices`.
        assert sub.gamma[0] == pytest.approx(_GAMMA_3[2])

    def test_singleton_and_full_subsets_are_valid(self) -> None:
        assert _parent().subset([1]).d == 1
        full = _parent().subset([0, 1, 2])
        np.testing.assert_allclose(full.correlation, _RHO_3)
        np.testing.assert_allclose(full.gamma, _GAMMA_3)

    @pytest.mark.parametrize("indices", [[0, 1], [0, 2], [1, 2], [2, 1, 0]])
    def test_subset_is_always_pd(self, indices: list[int]) -> None:
        # A principal submatrix of a PD matrix is PD — no repair possible
        # or needed. Construction would have raised otherwise.
        np.linalg.cholesky(_parent().subset(indices).correlation)

    def test_subset_matches_the_parent_margin(self) -> None:
        """The property under test: dropping a leg from parent draws gives
        the same law as drawing from the subset copula directly."""
        parent = _parent()
        rng = np.random.default_rng(0)
        from_parent = parent.sample(200_000, rng)[:, [0, 2]]
        from_subset = parent.subset([0, 2]).sample(200_000, rng)

        rho_parent = spearmanr(from_parent).statistic
        rho_subset = spearmanr(from_subset).statistic
        assert rho_parent == pytest.approx(rho_subset, abs=0.01)

        # Tail behaviour too — that is where the mixing variable bites.
        assert _lower_tail_frac(from_parent) == pytest.approx(
            _lower_tail_frac(from_subset), abs=0.02,
        )

    def test_subset_discriminates_between_pairs(self) -> None:
        """Guards the test above: the (0,2) and (1,2) margins really do
        differ, so matching them is not vacuous."""
        parent = _parent()
        rng = np.random.default_rng(1)
        u = parent.sample(200_000, rng)
        rho_02 = spearmanr(u[:, [0, 2]]).statistic
        rho_12 = spearmanr(u[:, [1, 2]]).statistic
        assert abs(rho_02 - rho_12) > 0.1

    def test_rejects_empty_indices(self) -> None:
        with pytest.raises(ValueError, match="at least 1 leg"):
            _parent().subset([])

    def test_rejects_duplicate_indices(self) -> None:
        with pytest.raises(ValueError, match="duplicates"):
            _parent().subset([0, 0])

    @pytest.mark.parametrize("bad", [[3], [-1], [0, 5]])
    def test_rejects_out_of_range_indices(self, bad: list[int]) -> None:
        with pytest.raises(ValueError, match="out of range"):
            _parent().subset(bad)


class TestFitNMVMPanel:
    def test_recovers_known_parameters_d3(self) -> None:
        mixing = _mixing()
        pit = _parent(mixing).sample(8000, np.random.default_rng(0))
        fit = fit_nmvm_panel(pit, ["SPX", "RUT", "NDX"], mixing)

        assert fit.converged
        assert fit.symbols == ("SPX", "RUT", "NDX")
        off_diag = np.triu_indices(3, k=1)
        np.testing.assert_allclose(
            fit.copula.correlation[off_diag], _RHO_3[off_diag], atol=0.1,
        )
        np.testing.assert_allclose(fit.copula.gamma, _GAMMA_3, atol=0.1)

    def test_fitted_correlation_is_pd(self) -> None:
        mixing = _mixing()
        pit = _parent(mixing).sample(8000, np.random.default_rng(0))
        fit = fit_nmvm_panel(pit, ["A", "B", "C"], mixing)
        # PD by construction (hyperspherical angles), never by repair.
        np.linalg.cholesky(fit.copula.correlation)

    def test_subset_by_symbol(self) -> None:
        mixing = _mixing()
        pit = _parent(mixing).sample(8000, np.random.default_rng(0))
        fit = fit_nmvm_panel(pit, ["SPX", "RUT", "NDX"], mixing)

        sub = fit.subset(["SPX", "NDX"])
        assert sub.d == 2
        assert sub.correlation[0, 1] == pytest.approx(
            fit.copula.correlation[0, 2],
        )
        np.testing.assert_allclose(
            sub.gamma, fit.copula.gamma[[0, 2]],
        )
        assert sub.mixing is mixing

    def test_subset_order_follows_request_not_panel(self) -> None:
        mixing = _mixing()
        pit = _parent(mixing).sample(8000, np.random.default_rng(0))
        fit = fit_nmvm_panel(pit, ["SPX", "RUT", "NDX"], mixing)
        sub = fit.subset(["NDX", "SPX"])
        np.testing.assert_allclose(
            sub.gamma, fit.copula.gamma[[2, 0]],
        )

    def test_subset_rejects_unknown_symbol(self) -> None:
        mixing = _mixing()
        pit = _parent(mixing).sample(8000, np.random.default_rng(0))
        fit = fit_nmvm_panel(pit, ["SPX", "RUT", "NDX"], mixing)
        with pytest.raises(ValueError, match="not in panel"):
            fit.subset(["SPX", "DAX"])

    def test_rejects_non_2d_pit(self) -> None:
        with pytest.raises(ValueError, match="2-D"):
            fit_nmvm_panel(np.ones(100), ["A"], _mixing())

    def test_rejects_symbol_column_mismatch(self) -> None:
        pit = _parent().sample(200, np.random.default_rng(0))
        with pytest.raises(ValueError, match="does not match pit columns"):
            fit_nmvm_panel(pit, ["A", "B"], _mixing())

    def test_rejects_duplicate_symbols(self) -> None:
        pit = _parent().sample(200, np.random.default_rng(0))
        with pytest.raises(ValueError, match="duplicate symbols"):
            fit_nmvm_panel(pit, ["A", "B", "A"], _mixing())

    def test_rejects_empty_symbol(self) -> None:
        pit = _parent().sample(200, np.random.default_rng(0))
        with pytest.raises(ValueError, match="empty symbol"):
            fit_nmvm_panel(pit, ["A", "", "C"], _mixing())


class TestNMVMPanelFitValidation:
    def test_rejects_symbol_count_mismatch(self) -> None:
        with pytest.raises(ValueError, match="symbols has length"):
            NMVMPanelFit(
                copula=_parent(), symbols=("A", "B"),
                log_likelihood=-1.0, n_obs=8000, n_params=6, converged=True,
            )

    def test_rejects_duplicate_symbols(self) -> None:
        with pytest.raises(ValueError, match="duplicate symbols"):
            NMVMPanelFit(
                copula=_parent(), symbols=("A", "B", "A"),
                log_likelihood=-1.0, n_obs=8000, n_params=6, converged=True,
            )


class TestPanelAvoidsAssemblyRepair:
    """The reason the panel route exists: three independently fitted ρ need
    not form a PD matrix, and the repair moves them off their fitted values.
    The panel fit cannot land there."""

    def test_assembly_can_violate_pd_and_gets_repaired(self) -> None:
        # ρ_01 = ρ_02 = 0.9 forces assets 1 and 2 to be strongly positively
        # correlated; ρ_12 = -0.9 asserts the opposite. det < 0.
        _, report = assemble_3asset(
            symbols=("A", "B", "C"),
            gamma_per_symbol={"A": -0.3, "B": -0.3, "C": -0.3},
            rho_per_pair={
                ("A", "B"): 0.9, ("A", "C"): 0.9, ("B", "C"): -0.9,
            },
            mixing=_mixing(),
        )
        assert report.pd_violation is not None
        det_before, frobenius = report.pd_violation
        assert det_before <= 0.0
        assert frobenius > 0.0
        # The repair changed the correlations away from what was fitted.
        assert not np.allclose(
            report.used_correlation, report.raw_correlation,
        )

    def test_panel_fit_has_no_repair_path(self) -> None:
        mixing = _mixing()
        pit = _parent(mixing).sample(8000, np.random.default_rng(0))
        fit = fit_nmvm_panel(pit, ["A", "B", "C"], mixing)
        # No report, no violation field, nothing to inspect: Σ is PD because
        # of how it is parameterised, for every point the optimiser visits.
        np.linalg.cholesky(fit.copula.correlation)
        assert not hasattr(fit, "pd_violation")
