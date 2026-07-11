"""NMVM multi-pair: joint fitter, 3-asset assembly, related types.

Fits per-pair NMVM copulas with the per-symbol skewness `gamma` shared across
every pair a symbol appears in, then stitches three pairwise fits into a single
3-asset copula (projecting to nearest-PD if the joint correlation needs it).
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Literal

import numpy as np
from scipy.optimize import minimize
from scipy.stats import norm

from eos.analytics.copulas._pit import clamp_pit
from eos.analytics.copulas.nmvm import MVMixingDistribution, NMVMCopula
from eos.analytics.estimators._nearest_pd import nearest_pd

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class NMVMJointFit:
    """Result of `fit_nmvm_joint`. Carries per-pair copulas plus the
    pre-extracted per-symbol γ for easy downstream assembly."""

    per_pair_copulas: dict[tuple[str, str], NMVMCopula]
    per_symbol_gamma: dict[str, float]
    mixing: MVMixingDistribution
    joint_log_likelihood: float
    n_pairs: int
    n_obs_total: int
    n_params: int
    converged: bool

    def __post_init__(self) -> None:
        if not self.per_pair_copulas:
            raise ValueError(
                "per_pair_copulas must contain at least 1 pair"
            )

        for key in self.per_pair_copulas:
            if not (isinstance(key, tuple) and len(key) == 2):
                raise ValueError(
                    f"per_pair_copulas keys must be 2-tuples; "
                    f"got {key!r}"
                )
            a, b = key
            if a == b:
                raise ValueError(
                    f"pair key has a == b: {key!r}"
                )

        symbols_in_pairs: set[str] = set()
        for a, b in self.per_pair_copulas:
            symbols_in_pairs.add(a)
            symbols_in_pairs.add(b)
        missing = symbols_in_pairs - set(self.per_symbol_gamma)
        if missing:
            raise ValueError(
                f"per_symbol_gamma missing entries for: "
                f"{sorted(missing)}"
            )

        for pair, copula in self.per_pair_copulas.items():
            if copula.mixing is not self.mixing:
                raise ValueError(
                    f"per_pair_copulas[{pair!r}].mixing is not the "
                    f"same object as fit.mixing (identity check)"
                )


def _build_symbol_index(
    pit_pairs: dict[tuple[str, str], np.ndarray],
) -> tuple[list[str], dict[str, int]]:
    symbols: set[str] = set()
    for a, b in pit_pairs:
        symbols.add(a)
        symbols.add(b)
    sorted_syms = sorted(symbols)
    return sorted_syms, {s: i for i, s in enumerate(sorted_syms)}


def _initial_rho_per_pair(
    pit_pairs: dict[tuple[str, str], np.ndarray],
) -> dict[tuple[str, str], float]:
    out: dict[tuple[str, str], float] = {}
    for pair, pit in pit_pairs.items():
        z = norm.ppf(clamp_pit(pit))
        c = float(np.corrcoef(z[:, 0], z[:, 1])[0, 1])
        # Clip away from ±1 strictly.
        c = max(-1.0 + 1e-6, min(1.0 - 1e-6, c))
        out[pair] = c
    return out


def fit_nmvm_joint(
    pit_pairs: dict[tuple[str, str], np.ndarray],
    mixing: MVMixingDistribution,
    *,
    gamma_init: dict[str, float] | None = None,
    rho_init: dict[tuple[str, str], float] | None = None,
    maxiter: int = 300,
) -> NMVMJointFit:
    """Jointly fit per-pair (γ_a, γ_b, ρ_ab) with γ shared across pairs
    that involve the same symbol. Mixing is pinned.

    Pair keys are 2-tuples; the column order of each PIT array follows
    the tuple order. `(SPX, RUT)` and `(RUT, SPX)` are distinct keys.
    """
    if not pit_pairs:
        raise ValueError("pit_pairs is empty; at least 1 pair required")

    sorted_pairs: list[tuple[tuple[str, str], np.ndarray]] = []
    for pair in sorted(pit_pairs.keys()):
        pit = pit_pairs[pair]
        a, b = pair
        if a == b:
            raise ValueError(f"pair {pair!r} has a == b")
        pit_arr = np.asarray(pit, dtype=float)
        if pit_arr.ndim != 2 or pit_arr.shape[1] != 2:
            raise ValueError(
                f"pair {pair!r} pit must have shape (n, 2); "
                f"got {pit_arr.shape}"
            )
        sorted_pairs.append((pair, pit_arr))

    symbols, sym_to_idx = _build_symbol_index(pit_pairs)
    N = len(symbols)
    K = len(sorted_pairs)
    n_params = N + K
    n_obs_total = sum(int(p.shape[0]) for _, p in sorted_pairs)
    n_min = max(50, 10 * n_params)
    if n_obs_total < n_min:
        raise ValueError(
            f"n_obs_total={n_obs_total} too small; need "
            f">= max(50, 10·n_params) = {n_min}"
        )

    if gamma_init is not None:
        if set(gamma_init.keys()) != set(symbols):
            diff = sorted(set(gamma_init.keys()) ^ set(symbols))
            raise ValueError(
                f"gamma_init keys do not match symbols; "
                f"symmetric difference: {diff}"
            )
        gamma_init_vec = np.array(
            [float(gamma_init[s]) for s in symbols],
        )
    else:
        gamma_init_vec = np.zeros(N)

    if rho_init is not None:
        if set(rho_init.keys()) != set(pit_pairs.keys()):
            pair_diff = sorted(set(rho_init.keys()) ^ set(pit_pairs.keys()))
            raise ValueError(
                f"rho_init keys do not match pit_pairs keys; "
                f"symmetric difference: {pair_diff}"
            )
        rho_dict = dict(rho_init)
    else:
        rho_dict = _initial_rho_per_pair(pit_pairs)
    # Convert ρ → θ via arcsin (the d=2 hyperspherical convention from
    # Spec A: ρ = sin θ).
    theta_init_vec = np.array(
        [float(np.arcsin(rho_dict[pair])) for pair, _ in sorted_pairs],
    )

    x0 = np.concatenate([gamma_init_vec, theta_init_vec])
    bounds: list[tuple[float, float]] = (
        [(-5.0, 5.0)] * N
        + [(-np.pi / 2 + 1e-6, np.pi / 2 - 1e-6)] * K
    )

    def _nll(params: np.ndarray) -> float:
        gamma_vec = params[:N]
        theta_vec = params[N:]
        total_ll = 0.0
        for k, (pair, pit) in enumerate(sorted_pairs):
            a, b = pair
            i_a = sym_to_idx[a]
            i_b = sym_to_idx[b]
            rho_k = float(np.sin(theta_vec[k]))
            gamma_pair = np.array([gamma_vec[i_a], gamma_vec[i_b]])
            try:
                copula = NMVMCopula.from_bivariate(
                    rho=rho_k, gamma=gamma_pair, mixing=mixing,
                )
            except ValueError:
                return 1e12
            try:
                ll = float(copula.logpdf(pit).sum())
            except (ValueError, np.linalg.LinAlgError):
                return 1e12
            if not np.isfinite(ll):
                return 1e12
            total_ll += ll
        return -total_ll / n_obs_total

    log.info(
        "fit_nmvm_joint.start",
        extra={
            "n_pairs": K, "n_symbols": N, "n_params": n_params,
            "n_obs_total": n_obs_total,
        },
    )
    result = minimize(
        _nll, x0=x0, method="L-BFGS-B", bounds=bounds,
        options={"maxiter": maxiter, "ftol": 1e-10},
    )
    if not result.success:
        raise RuntimeError(
            f"fit_nmvm_joint did not converge: {result.message}"
        )

    gamma_final = result.x[:N]
    theta_final = result.x[N:]
    per_symbol_gamma = {
        sym: float(gamma_final[i]) for i, sym in enumerate(symbols)
    }
    per_pair_copulas: dict[tuple[str, str], NMVMCopula] = {}
    for k, (pair, _) in enumerate(sorted_pairs):
        a, b = pair
        i_a = sym_to_idx[a]
        i_b = sym_to_idx[b]
        rho_k = float(np.sin(theta_final[k]))
        per_pair_copulas[pair] = NMVMCopula.from_bivariate(
            rho=rho_k,
            gamma=np.array([gamma_final[i_a], gamma_final[i_b]]),
            mixing=mixing,
        )

    joint_log_likelihood = -float(result.fun) * n_obs_total
    log.info(
        "fit_nmvm_joint.done",
        extra={
            "converged": bool(result.success),
            "n_iter": int(result.nit),
            "joint_log_likelihood": joint_log_likelihood,
        },
    )
    return NMVMJointFit(
        per_pair_copulas=per_pair_copulas,
        per_symbol_gamma=per_symbol_gamma,
        mixing=mixing,
        joint_log_likelihood=joint_log_likelihood,
        n_pairs=K,
        n_obs_total=n_obs_total,
        n_params=n_params,
        converged=bool(result.success),
    )


_ASSEMBLY_PD_TOL = 1e-10


@dataclass(frozen=True)
class _AssemblyReport:
    """Diagnostic byproduct of assemble_3asset. Consumers typically
    discard via `copula, _ = assemble_3asset(...)`, but may inspect
    fields for logging or fail-strict behaviour."""

    symbols: tuple[str, str, str]
    pd_violation: tuple[float, float] | None
    raw_correlation: np.ndarray
    used_correlation: np.ndarray

    def __post_init__(self) -> None:
        if len(self.symbols) != 3:
            raise ValueError(
                f"symbols must have length 3; got {len(self.symbols)}"
            )


def _rho_lookup(
    rho_per_pair: dict[tuple[str, str], float],
    a: str, b: str,
) -> float:
    """Try (a, b) first; if absent try (b, a); raise if neither found."""
    if (a, b) in rho_per_pair:
        return float(rho_per_pair[(a, b)])
    if (b, a) in rho_per_pair:
        return float(rho_per_pair[(b, a)])
    raise ValueError(
        f"rho_per_pair missing entry for pair ({a}, {b}) "
        f"(also tried reversed)"
    )


def assemble_3asset(
    symbols: tuple[str, str, str],
    gamma_per_symbol: dict[str, float],
    rho_per_pair: dict[tuple[str, str], float],
    mixing: MVMixingDistribution,
    *,
    gamma_mode: Literal["vector", "scalar"] = "vector",
    pd_tol: float = _ASSEMBLY_PD_TOL,
) -> tuple[NMVMCopula, _AssemblyReport]:
    """Stitch three pairwise (γ, ρ) fits into a 3-D NMVMCopula.

    Builds Σ_3x3 from `rho_per_pair`. If the triangle-like determinant
    condition is violated (D ≤ pd_tol), projects Σ to nearest-PD via
    Higham's algorithm and records the projection in the report.
    Either tuple order is accepted in `rho_per_pair` lookups.

    Returns (copula, _AssemblyReport).
    """
    if len(symbols) != 3:
        raise ValueError(
            f"symbols must have length 3; got {len(symbols)}"
        )
    for s in symbols:
        if not s:
            raise ValueError("empty symbol not allowed")
    if len(set(symbols)) != 3:
        raise ValueError(f"duplicate symbols in {symbols}")

    # γ lookup.
    missing_gamma = [s for s in symbols if s not in gamma_per_symbol]
    if missing_gamma:
        raise ValueError(
            f"gamma_per_symbol missing entries for: {missing_gamma}"
        )
    gamma = np.array(
        [float(gamma_per_symbol[s]) for s in symbols],
    )

    # ρ lookups.
    rho_01 = _rho_lookup(rho_per_pair, symbols[0], symbols[1])
    rho_02 = _rho_lookup(rho_per_pair, symbols[0], symbols[2])
    rho_12 = _rho_lookup(rho_per_pair, symbols[1], symbols[2])
    for label, r in (("01", rho_01), ("02", rho_02), ("12", rho_12)):
        if not (-1.0 < r < 1.0):
            raise ValueError(
                f"rho {label} must be in (-1, 1); got {r}"
            )

    raw_corr = np.array([
        [1.0, rho_01, rho_02],
        [rho_01, 1.0, rho_12],
        [rho_02, rho_12, 1.0],
    ])

    # Determinant condition for d=3 unit-diagonal correlation.
    det_3 = (
        1.0
        + 2.0 * rho_01 * rho_02 * rho_12
        - rho_01 ** 2 - rho_02 ** 2 - rho_12 ** 2
    )
    if det_3 > pd_tol:
        used_corr = raw_corr
        report = _AssemblyReport(
            symbols=symbols,
            pd_violation=None,
            raw_correlation=raw_corr,
            used_correlation=used_corr,
        )
    else:
        used_corr = nearest_pd(raw_corr)
        frobenius = float(
            np.linalg.norm(used_corr - raw_corr, ord="fro"),
        )
        log.info(
            "assemble_3asset.pd_projected",
            extra={
                "symbols": symbols,
                "det_before": det_3,
                "frobenius_correction": frobenius,
            },
        )
        report = _AssemblyReport(
            symbols=symbols,
            pd_violation=(det_3, frobenius),
            raw_correlation=raw_corr,
            used_correlation=used_corr,
        )

    copula = NMVMCopula(
        correlation=used_corr,
        gamma=gamma,
        mixing=mixing,
        gamma_mode=gamma_mode,
    )
    return copula, report
