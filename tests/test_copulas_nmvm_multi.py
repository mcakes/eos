"""Tests for eos.analytics.copulas.nmvm_multi — joint multi-pair fitter,
3-asset assembly, and related types."""
from __future__ import annotations

import numpy as np
import pytest

from eos.analytics.copulas.nmvm import MVMixingDistribution, NMVMCopula
from eos.analytics.copulas.nmvm_multi import NMVMJointFit


def _mixing() -> MVMixingDistribution:
    return MVMixingDistribution(
        w_values=np.array([0.3, 1.0, 3.0]),
        pi_values=np.array([0.2, 0.7, 0.1]),
    )


def _pair_copula(
    rho: float, gamma_a: float, gamma_b: float,
    mixing: MVMixingDistribution,
) -> NMVMCopula:
    return NMVMCopula.from_bivariate(
        rho=rho,
        gamma=np.array([gamma_a, gamma_b]),
        mixing=mixing,
    )


def _valid_joint_fit(
    mixing: MVMixingDistribution | None = None,
    **overrides,
) -> NMVMJointFit:
    if mixing is None:
        mixing = _mixing()
    defaults = dict(
        per_pair_copulas={
            ("SPX", "RUT"): _pair_copula(0.6, -0.4, -0.3, mixing),
            ("SPX", "NDX"): _pair_copula(0.5, -0.4, -0.2, mixing),
            ("RUT", "NDX"): _pair_copula(0.4, -0.3, -0.2, mixing),
        },
        per_symbol_gamma={"SPX": -0.4, "RUT": -0.3, "NDX": -0.2},
        mixing=mixing,
        joint_log_likelihood=-1234.5,
        n_pairs=3,
        n_obs_total=15000,
        n_params=6,
        converged=True,
    )
    defaults.update(overrides)
    return NMVMJointFit(**defaults)


class TestNMVMJointFit:
    def test_valid_construction(self) -> None:
        fit = _valid_joint_fit()
        assert fit.n_pairs == 3
        assert fit.converged is True

    def test_rejects_empty_per_pair_copulas(self) -> None:
        with pytest.raises(ValueError, match="per_pair_copulas"):
            _valid_joint_fit(per_pair_copulas={})

    def test_rejects_non_tuple_pair_key(self) -> None:
        m = _mixing()
        with pytest.raises(ValueError, match="2-tuple"):
            _valid_joint_fit(
                mixing=m,
                per_pair_copulas={
                    "SPX-RUT": _pair_copula(0.6, -0.4, -0.3, m),
                },
                per_symbol_gamma={"SPX": -0.4, "RUT": -0.3},
                n_pairs=1, n_obs_total=5000, n_params=3,
            )

    def test_rejects_self_pair(self) -> None:
        m = _mixing()
        with pytest.raises(ValueError, match="a == b"):
            _valid_joint_fit(
                mixing=m,
                per_pair_copulas={
                    ("SPX", "SPX"): _pair_copula(0.6, -0.4, -0.4, m),
                },
                per_symbol_gamma={"SPX": -0.4},
                n_pairs=1, n_obs_total=5000, n_params=2,
            )

    def test_rejects_missing_symbol_in_per_symbol_gamma(self) -> None:
        m = _mixing()
        with pytest.raises(ValueError, match="NDX"):
            _valid_joint_fit(
                mixing=m,
                per_pair_copulas={
                    ("SPX", "RUT"): _pair_copula(0.6, -0.4, -0.3, m),
                    ("SPX", "NDX"): _pair_copula(0.5, -0.4, -0.2, m),
                },
                # Missing NDX.
                per_symbol_gamma={"SPX": -0.4, "RUT": -0.3},
            )

    def test_rejects_mixing_identity_mismatch(self) -> None:
        m1 = _mixing()
        m2 = _mixing()  # Equal but distinct object.
        with pytest.raises(ValueError, match="mixing"):
            NMVMJointFit(
                per_pair_copulas={
                    ("A", "B"): _pair_copula(0.4, -0.2, -0.1, m1),
                },
                per_symbol_gamma={"A": -0.2, "B": -0.1},
                mixing=m2,                                    # Different object.
                joint_log_likelihood=-100.0,
                n_pairs=1, n_obs_total=5000, n_params=3,
                converged=True,
            )


from eos.analytics.copulas.nmvm_multi import fit_nmvm_joint


def _sample_joint_pits(
    *,
    gamma_per_symbol: dict[str, float],
    rho_per_pair: dict[tuple[str, str], float],
    mixing: MVMixingDistribution,
    n_per_pair: int,
    seed: int,
) -> dict[tuple[str, str], np.ndarray]:
    """Sample PIT obs per pair from per-pair NMVMCopulas constructed
    with the given (γ, ρ, mixing). Used as the test ground truth."""
    out: dict[tuple[str, str], np.ndarray] = {}
    rng = np.random.default_rng(seed)
    for pair, rho in rho_per_pair.items():
        a, b = pair
        copula = NMVMCopula.from_bivariate(
            rho=rho,
            gamma=np.array([gamma_per_symbol[a], gamma_per_symbol[b]]),
            mixing=mixing,
        )
        out[pair] = copula.sample(n_per_pair, rng)
    return out


class TestFitNmvmJoint:
    def test_parameter_recovery_3sym_3pair(self) -> None:
        """Fit on 3 seeds; require ≥2 to recover within tolerance.
        The 2-of-3 acceptance criterion absorbs known finite-sample
        MLE noise — at n=5000 obs per pair, one seed will occasionally
        miss tolerance for one parameter (this is a property of the
        likelihood landscape, not of the fitter)."""
        mixing = _mixing()
        true_gamma = {"SPX": -0.4, "RUT": -0.3, "NDX": -0.2}
        true_rho = {
            ("SPX", "RUT"): 0.6,
            ("SPX", "NDX"): 0.5,
            ("RUT", "NDX"): 0.4,
        }
        seeds = [0, 1, 2]
        passed_seeds: list[int] = []
        failures: list[str] = []
        for seed in seeds:
            pit_pairs = _sample_joint_pits(
                gamma_per_symbol=true_gamma, rho_per_pair=true_rho,
                mixing=mixing, n_per_pair=5000, seed=seed,
            )
            fit = fit_nmvm_joint(pit_pairs, mixing=mixing)
            if not fit.converged:
                failures.append(f"seed={seed}: not converged")
                continue
            seed_ok = True
            for sym, g_true in true_gamma.items():
                got = fit.per_symbol_gamma[sym]
                if abs(got - g_true) > 0.1:
                    failures.append(
                        f"seed={seed}: gamma_{sym} = {got:.3f} vs true {g_true}"
                    )
                    seed_ok = False
            for pair, rho_true in true_rho.items():
                rho_got = float(fit.per_pair_copulas[pair].correlation[0, 1])
                if abs(rho_got - rho_true) > 0.05:
                    failures.append(
                        f"seed={seed}: rho_{pair} = {rho_got:.3f} vs true {rho_true}"
                    )
                    seed_ok = False
            if seed_ok:
                passed_seeds.append(seed)
        assert len(passed_seeds) >= 2, (
            f"Parameter recovery failed on >1 of 3 seeds. Passed: "
            f"{passed_seeds}. Failures: {failures}"
        )

    def test_gamma_shared_bit_exact_across_pairs(self) -> None:
        """A symbol appearing in 2 pairs must have bit-identical γ in
        each pair's copula (joint fitter literally shares the same
        scalar)."""
        mixing = _mixing()
        true_gamma = {"SPX": -0.4, "RUT": -0.3, "NDX": -0.2}
        true_rho = {
            ("SPX", "RUT"): 0.5,
            ("SPX", "NDX"): 0.4,
            ("RUT", "NDX"): 0.3,
        }
        pit_pairs = _sample_joint_pits(
            gamma_per_symbol=true_gamma, rho_per_pair=true_rho,
            mixing=mixing, n_per_pair=3000, seed=0,
        )
        fit = fit_nmvm_joint(pit_pairs, mixing=mixing)
        # SPX appears in (SPX, RUT) and (SPX, NDX). gamma_SPX in each
        # copula's gamma vector must be bit-equal.
        spx_in_spxrut = fit.per_pair_copulas[("SPX", "RUT")].gamma[0]
        spx_in_spxndx = fit.per_pair_copulas[("SPX", "NDX")].gamma[0]
        assert spx_in_spxrut == spx_in_spxndx
        assert spx_in_spxrut == fit.per_symbol_gamma["SPX"]

    def test_per_symbol_gamma_matches_per_pair_extraction(self) -> None:
        mixing = _mixing()
        pit_pairs = _sample_joint_pits(
            gamma_per_symbol={"SPX": -0.4, "RUT": -0.3, "NDX": -0.2},
            rho_per_pair={
                ("SPX", "RUT"): 0.5,
                ("SPX", "NDX"): 0.4,
                ("RUT", "NDX"): 0.3,
            },
            mixing=mixing, n_per_pair=3000, seed=0,
        )
        fit = fit_nmvm_joint(pit_pairs, mixing=mixing)
        # For every pair, per_symbol_gamma matches the per-pair copula's γ.
        for (a, b), copula in fit.per_pair_copulas.items():
            assert fit.per_symbol_gamma[a] == float(copula.gamma[0])
            assert fit.per_symbol_gamma[b] == float(copula.gamma[1])

    def test_mixing_identity_preserved(self) -> None:
        mixing_in = _mixing()
        pit_pairs = _sample_joint_pits(
            gamma_per_symbol={"SPX": -0.4, "RUT": -0.3},
            rho_per_pair={("SPX", "RUT"): 0.5},
            mixing=mixing_in, n_per_pair=3000, seed=0,
        )
        fit = fit_nmvm_joint(pit_pairs, mixing=mixing_in)
        assert fit.mixing is mixing_in
        for copula in fit.per_pair_copulas.values():
            assert copula.mixing is mixing_in

    def test_n_params_formula(self) -> None:
        mixing = _mixing()
        pit_pairs = _sample_joint_pits(
            gamma_per_symbol={"SPX": -0.4, "RUT": -0.3, "NDX": -0.2},
            rho_per_pair={
                ("SPX", "RUT"): 0.5,
                ("SPX", "NDX"): 0.4,
                ("RUT", "NDX"): 0.3,
            },
            mixing=mixing, n_per_pair=3000, seed=0,
        )
        fit = fit_nmvm_joint(pit_pairs, mixing=mixing)
        # 3 symbols + 3 pairs = 6 free params.
        assert fit.n_params == 6

    def test_sorted_symbol_determinism(self) -> None:
        """Calling fit twice with the same input but different dict
        insertion order yields identical output."""
        mixing = _mixing()
        true_gamma = {"NDX": -0.2, "SPX": -0.4, "RUT": -0.3}
        true_rho = {
            ("RUT", "NDX"): 0.3,
            ("SPX", "NDX"): 0.4,
            ("SPX", "RUT"): 0.5,
        }
        pit_pairs_a = _sample_joint_pits(
            gamma_per_symbol=true_gamma, rho_per_pair=true_rho,
            mixing=mixing, n_per_pair=3000, seed=0,
        )
        # Rebuild with different iteration order — should produce
        # exactly the same fit because the fitter sorts symbols
        # internally.
        pit_pairs_b = {
            k: pit_pairs_a[k]
            for k in sorted(pit_pairs_a.keys())
        }
        fit_a = fit_nmvm_joint(pit_pairs_a, mixing=mixing)
        fit_b = fit_nmvm_joint(pit_pairs_b, mixing=mixing)
        for sym in fit_a.per_symbol_gamma:
            assert fit_a.per_symbol_gamma[sym] == fit_b.per_symbol_gamma[sym]


class TestFitNmvmJointErrors:
    def test_rejects_empty_pit_pairs(self) -> None:
        with pytest.raises(ValueError, match="empty"):
            fit_nmvm_joint({}, mixing=_mixing())

    def test_rejects_self_pair(self) -> None:
        with pytest.raises(ValueError, match="a == b"):
            fit_nmvm_joint(
                {("SPX", "SPX"): np.zeros((100, 2))},
                mixing=_mixing(),
            )

    def test_rejects_wrong_pit_shape(self) -> None:
        with pytest.raises(ValueError, match="shape"):
            fit_nmvm_joint(
                {("SPX", "RUT"): np.zeros((100, 3))},
                mixing=_mixing(),
            )

    def test_rejects_too_few_observations(self) -> None:
        # 2 obs total, 3 params minimum.
        with pytest.raises(ValueError, match="n_obs_total"):
            fit_nmvm_joint(
                {
                    ("SPX", "RUT"): np.array(
                        [[0.3, 0.5], [0.4, 0.6]],
                    ),
                },
                mixing=_mixing(),
            )

    def test_rejects_gamma_init_key_mismatch(self) -> None:
        mixing = _mixing()
        pit_pairs = _sample_joint_pits(
            gamma_per_symbol={"SPX": -0.4, "RUT": -0.3},
            rho_per_pair={("SPX", "RUT"): 0.5},
            mixing=mixing, n_per_pair=3000, seed=0,
        )
        with pytest.raises(ValueError, match="gamma_init"):
            fit_nmvm_joint(
                pit_pairs, mixing=mixing,
                gamma_init={"SPX": 0.0, "BTC": 0.0},  # BTC not in pairs.
            )

    def test_rejects_rho_init_key_mismatch(self) -> None:
        mixing = _mixing()
        pit_pairs = _sample_joint_pits(
            gamma_per_symbol={"SPX": -0.4, "RUT": -0.3},
            rho_per_pair={("SPX", "RUT"): 0.5},
            mixing=mixing, n_per_pair=3000, seed=0,
        )
        with pytest.raises(ValueError, match="rho_init"):
            fit_nmvm_joint(
                pit_pairs, mixing=mixing,
                rho_init={("RUT", "SPX"): 0.5},  # Reversed order.
            )

    def test_non_convergence_raises_runtime_error(self) -> None:
        """Force non-convergence via maxiter=1 on a non-trivial fit;
        exercises the `result.success == False` → RuntimeError path."""
        mixing = _mixing()
        pit_pairs = _sample_joint_pits(
            gamma_per_symbol={"SPX": -0.5, "RUT": -0.4, "NDX": -0.3},
            rho_per_pair={
                ("SPX", "RUT"): 0.6,
                ("SPX", "NDX"): 0.5,
                ("RUT", "NDX"): 0.4,
            },
            mixing=mixing, n_per_pair=2000, seed=0,
        )
        with pytest.raises(RuntimeError, match="converge"):
            fit_nmvm_joint(pit_pairs, mixing=mixing, maxiter=1)


import warnings

from eos.analytics.copulas.nmvm_multi import (
    assemble_3asset,
)


class TestAssemble3Asset:
    def test_pd_clean_input_no_projection(self) -> None:
        symbols = ("SPX", "RUT", "NDX")
        gamma_per_symbol = {"SPX": -0.4, "RUT": -0.3, "NDX": -0.2}
        rho_per_pair = {
            ("SPX", "RUT"): 0.5,
            ("SPX", "NDX"): 0.4,
            ("RUT", "NDX"): 0.3,
        }
        mixing = _mixing()
        copula, report = assemble_3asset(
            symbols, gamma_per_symbol, rho_per_pair, mixing,
        )
        assert copula.d == 3
        assert report.pd_violation is None
        np.testing.assert_array_equal(
            report.raw_correlation, report.used_correlation,
        )

    def test_pd_violating_input_triggers_projection(self) -> None:
        symbols = ("A", "B", "C")
        gamma_per_symbol = {"A": -0.4, "B": -0.3, "C": -0.2}
        # 1 + 2·0.99·0.99·(−0.99) − 3·0.9801 = ~ −0.998 → non-PD.
        rho_per_pair = {
            ("A", "B"): 0.99,
            ("A", "C"): 0.99,
            ("B", "C"): -0.99,
        }
        mixing = _mixing()
        copula, report = assemble_3asset(
            symbols, gamma_per_symbol, rho_per_pair, mixing,
        )
        assert copula.d == 3
        assert report.pd_violation is not None
        det_before, frobenius = report.pd_violation
        assert det_before < 0
        assert frobenius > 0
        # Output correlation is PD.
        np.linalg.cholesky(copula.correlation + 1e-8 * np.eye(3))

    def test_either_tuple_order_accepted_in_rho_lookup(self) -> None:
        symbols = ("SPX", "RUT", "NDX")
        gamma = {"SPX": -0.1, "RUT": -0.1, "NDX": -0.1}
        # All pairs in reversed order.
        rho = {
            ("RUT", "SPX"): 0.5,
            ("NDX", "SPX"): 0.4,
            ("NDX", "RUT"): 0.3,
        }
        mixing = _mixing()
        copula, _ = assemble_3asset(symbols, gamma, rho, mixing)
        assert copula.correlation[0, 1] == pytest.approx(0.5)
        assert copula.correlation[0, 2] == pytest.approx(0.4)
        assert copula.correlation[1, 2] == pytest.approx(0.3)

    def test_round_trip_from_joint_fit(self) -> None:
        mixing = _mixing()
        true_gamma = {"SPX": -0.4, "RUT": -0.3, "NDX": -0.2}
        true_rho = {
            ("SPX", "RUT"): 0.6,
            ("SPX", "NDX"): 0.5,
            ("RUT", "NDX"): 0.4,
        }
        pit_pairs = _sample_joint_pits(
            gamma_per_symbol=true_gamma, rho_per_pair=true_rho,
            mixing=mixing, n_per_pair=5000, seed=0,
        )
        fit = fit_nmvm_joint(pit_pairs, mixing=mixing)
        rho_from_fit = {
            pair: float(c.correlation[0, 1])
            for pair, c in fit.per_pair_copulas.items()
        }
        copula, _ = assemble_3asset(
            ("SPX", "RUT", "NDX"),
            fit.per_symbol_gamma, rho_from_fit, mixing,
        )
        # Recovered gamma within 0.1 of truth (Task 5 recovery
        # tolerance) — assembly just packs values, doesn't degrade.
        for i, sym in enumerate(("SPX", "RUT", "NDX")):
            assert copula.gamma[i] == pytest.approx(
                true_gamma[sym], abs=0.1,
            )
        # PD by construction.
        np.linalg.cholesky(copula.correlation + 1e-8 * np.eye(3))


class TestAssemble3AssetErrors:
    def test_rejects_wrong_symbol_count(self) -> None:
        with pytest.raises(ValueError):
            assemble_3asset(
                ("A", "B"),                              # type: ignore[arg-type]
                {"A": 0.0, "B": 0.0},
                {("A", "B"): 0.5},
                _mixing(),
            )

    def test_rejects_duplicate_symbol(self) -> None:
        with pytest.raises(ValueError, match="duplicate"):
            assemble_3asset(
                ("A", "A", "B"),
                {"A": 0.0, "B": 0.0},
                {("A", "B"): 0.5},
                _mixing(),
            )

    def test_rejects_missing_gamma_entry(self) -> None:
        with pytest.raises(ValueError, match="C"):
            assemble_3asset(
                ("A", "B", "C"),
                {"A": 0.0, "B": 0.0},                    # Missing C.
                {
                    ("A", "B"): 0.5,
                    ("A", "C"): 0.4,
                    ("B", "C"): 0.3,
                },
                _mixing(),
            )

    def test_rejects_missing_rho_entry(self) -> None:
        with pytest.raises(ValueError, match=r"\(B, C\)"):
            assemble_3asset(
                ("A", "B", "C"),
                {"A": 0.0, "B": 0.0, "C": 0.0},
                {("A", "B"): 0.5, ("A", "C"): 0.4},      # Missing (B, C).
                _mixing(),
            )

    def test_rejects_rho_out_of_range(self) -> None:
        with pytest.raises(ValueError, match="rho"):
            assemble_3asset(
                ("A", "B", "C"),
                {"A": 0.0, "B": 0.0, "C": 0.0},
                {
                    ("A", "B"): 1.0,                     # Boundary.
                    ("A", "C"): 0.4,
                    ("B", "C"): 0.3,
                },
                _mixing(),
            )

    def test_scalar_mode_with_unequal_gamma_warns(self) -> None:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            assemble_3asset(
                ("A", "B", "C"),
                {"A": -0.4, "B": -0.3, "C": -0.2},       # Unequal.
                {
                    ("A", "B"): 0.5,
                    ("A", "C"): 0.4,
                    ("B", "C"): 0.3,
                },
                _mixing(),
                gamma_mode="scalar",
            )
            assert any(
                "scalar" in str(w.message).lower() for w in caught
            )
