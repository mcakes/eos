"""Tests for eos.analytics.estimators._nearest_pd."""
from __future__ import annotations

import numpy as np
import pytest
from scipy.linalg import polar

from eos.analytics.estimators._nearest_pd import nearest_pd


def _is_pd(matrix: np.ndarray) -> bool:
    """Bare Cholesky — no ridge shift.

    This used to read `cholesky(matrix + eps·I)`, mirroring a `+ eps·I` in
    nearest_pd's own convergence check. Both were wrong in the same
    direction, so the tests could not see the bug: a returned matrix with a
    small *negative* eigenvalue passed the shifted check here and failed the
    bare Cholesky that NMVMCopula actually runs. Callers validate with a bare
    Cholesky, so the tests must too.
    """
    try:
        np.linalg.cholesky(matrix)
        return True
    except np.linalg.LinAlgError:
        return False


def _nearest_pd_via_polar(matrix: np.ndarray) -> np.ndarray:
    """Independent oracle: single Higham step using scipy.linalg.polar.
    The symmetric polar factor (U,P) of a symmetric matrix gives the
    PSD projection (P_+ = (A + |A|)/2). Different code path from
    numpy.linalg.eigh-based clipping; suitable as an oracle for
    PSD-projected once."""
    sym = (matrix + matrix.T) / 2
    _, P = polar(sym)
    return (sym + P) / 2


class TestNearestPdFastPath:
    def test_identity_returns_identity(self) -> None:
        eye = np.eye(3)
        result = nearest_pd(eye)
        np.testing.assert_allclose(result, eye, atol=1e-12)

    def test_already_pd_with_off_diagonals_returns_input(self) -> None:
        rho = np.array([
            [1.0, 0.5, 0.3],
            [0.5, 1.0, 0.2],
            [0.3, 0.2, 1.0],
        ])
        result = nearest_pd(rho)
        np.testing.assert_allclose(result, rho, atol=1e-12)

    def test_asymmetric_input_is_symmetrised(self) -> None:
        asym = np.array([[1.0, 0.5], [0.3, 1.0]])
        result = nearest_pd(asym)
        np.testing.assert_allclose(result, result.T, atol=1e-12)
        assert result[0, 1] == pytest.approx(0.4, abs=1e-12)


class TestNearestPdProjection:
    def test_non_pd_triple_becomes_pd(self) -> None:
        """The Spec A spec-fix matrix — D < 0."""
        non_pd = np.array([
            [1.0, 0.9, 0.9],
            [0.9, 1.0, -0.9],
            [0.9, -0.9, 1.0],
        ])
        result = nearest_pd(non_pd)
        assert _is_pd(result)
        # Output is symmetric.
        np.testing.assert_allclose(result, result.T, atol=1e-10)

    def test_unit_diagonal_preserved_when_input_has_it(self) -> None:
        non_pd = np.array([
            [1.0, 0.99, 0.99],
            [0.99, 1.0, -0.99],
            [0.99, -0.99, 1.0],
        ])
        result = nearest_pd(non_pd)
        np.testing.assert_allclose(np.diag(result), 1.0, atol=1e-14)

    def test_non_unit_diagonal_NOT_forced_to_one(self) -> None:
        # Covariance matrix (non-unit diagonal).
        cov_non_pd = np.array([
            [2.0, 1.9, 1.9],
            [1.9, 0.5, -0.4],
            [1.9, -0.4, 0.5],
        ])
        result = nearest_pd(cov_non_pd)
        assert _is_pd(result)
        # Diagonal NOT forced to 1.
        assert not np.allclose(np.diag(result), 1.0, atol=0.1)

    def test_psd_singular_input_lifted_to_pd(self) -> None:
        # Identity with one zero on the diagonal — PSD but singular.
        psd_singular = np.array([
            [1.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
        ])
        result = nearest_pd(psd_singular)
        assert _is_pd(result)
        # Smallest eigenvalue lifted off zero.
        evals = np.linalg.eigvalsh(result)
        assert evals.min() > 1e-9

    def test_against_polar_oracle_one_step(self) -> None:
        """Compare against polar-decomposition route on a case where
        a single PSD projection is sufficient (so the oracle's
        single-step result matches Higham's converged result)."""
        # Mildly non-PD; converges in one PSD projection.
        mat = np.array([
            [1.0, 0.7, 0.7],
            [0.7, 1.0, -0.5],
            [0.7, -0.5, 1.0],
        ])
        ours = nearest_pd(mat)
        # Oracle's symmetric polar factor projection (un-rescaled diag).
        sym = (mat + mat.T) / 2
        _, P = polar(sym)
        oracle = (sym + P) / 2
        # After unit-diagonal projection, diagonals should match;
        # off-diagonals close (single-step polar vs iterated Higham
        # diverge for unit-diag inputs, so check off-diagonals at
        # looser tolerance).
        np.testing.assert_allclose(np.diag(ours), 1.0, atol=1e-12)
        # Check only off-diagonal elements — our unit-diag projection
        # legitimately changes the diagonal vs the polar oracle (which
        # does not enforce unit diagonal), so max(|ours - oracle|) would
        # always capture the diagonal difference (~0.10).
        off_diag_mask = ~np.eye(3, dtype=bool)
        np.testing.assert_allclose(
            np.abs(ours[off_diag_mask] - oracle[off_diag_mask]).max(),
            0.0,
            atol=0.05,
        )


class TestNearestPdPostcondition:
    """The contract: the result passes a *bare* Cholesky, because that is
    how NMVMCopula validates a correlation matrix it is handed."""

    @pytest.mark.parametrize(
        ("name", "raw"),
        [
            ("indefinite_triple", np.array([
                [1.0, 0.9, 0.9],
                [0.9, 1.0, -0.9],
                [0.9, -0.9, 1.0],
            ])),
            ("near_pd_triple", np.array([
                [1.0, 0.99, 0.99],
                [0.99, 1.0, 0.96],
                [0.99, 0.96, 1.0],
            ])),
            ("rank_one", np.ones((3, 3))),
            ("duplicate_asset", np.array([
                [1.0, 1.0, 0.5],
                [1.0, 1.0, 0.5],
                [0.5, 0.5, 1.0],
            ])),
        ],
    )
    def test_result_has_strictly_positive_eigenvalues(
        self, name: str, raw: np.ndarray,
    ) -> None:
        # Regression: the indefinite triple used to come back with a
        # smallest eigenvalue of ≈ -9e-9 — the convergence check tested
        # `Y + eps·I` but the function returned `Y`. NMVMCopula then raised
        # "correlation must be positive-definite", so assemble_3asset's
        # repair path did not repair, it exploded.
        result = nearest_pd(raw)
        assert _is_pd(result)
        assert np.linalg.eigvalsh(result).min() > 0.0

    def test_repaired_matrix_is_accepted_by_nmvm_copula(self) -> None:
        """End-to-end: the whole point of the repair is that the result can
        actually be used to build a copula."""
        from eos.analytics.copulas.nmvm import (
            MVMixingDistribution,
            NMVMCopula,
        )

        repaired = nearest_pd(np.array([
            [1.0, 0.9, 0.9],
            [0.9, 1.0, -0.9],
            [0.9, -0.9, 1.0],
        ]))
        copula = NMVMCopula(                       # must not raise
            correlation=repaired,
            gamma=np.array([-0.3, -0.3, -0.3]),
            mixing=MVMixingDistribution(
                w_values=np.array([0.3, 1.0, 3.0]),
                pi_values=np.array([0.2, 0.7, 0.1]),
            ),
        )
        assert copula.d == 3

    def test_exhausted_iterations_still_return_pd(self) -> None:
        """max_iter=1 cannot converge here, but the eigenvalue floor at the
        end must still deliver something usable rather than a near-miss."""
        result = nearest_pd(
            np.array([
                [1.0, 0.9, 0.9],
                [0.9, 1.0, -0.9],
                [0.9, -0.9, 1.0],
            ]),
            max_iter=1,
        )
        assert _is_pd(result)
        np.testing.assert_allclose(np.diag(result), 1.0, atol=1e-12)

    def test_repair_is_a_nudge_not_a_rewrite(self) -> None:
        near = np.array([
            [1.0, 0.99, 0.99],
            [0.99, 1.0, 0.96],
            [0.99, 0.96, 1.0],
        ])
        assert np.linalg.eigvalsh(near).min() < 0.0    # genuinely indefinite
        result = nearest_pd(near)
        assert _is_pd(result)
        assert np.linalg.norm(result - near, ord="fro") < 0.05


class TestNearestPdErrors:
    def test_rejects_non_square(self) -> None:
        with pytest.raises(ValueError, match="square"):
            nearest_pd(np.zeros((3, 4)))

    def test_rejects_1d_input(self) -> None:
        with pytest.raises(ValueError, match="2-D"):
            nearest_pd(np.zeros(3))

    def test_rejects_nonpositive_max_iter(self) -> None:
        with pytest.raises(ValueError, match="max_iter"):
            nearest_pd(np.eye(3), max_iter=0)

    def test_non_convergence_raises_runtime_error(self) -> None:
        # A genuinely-non-PD case with max_iter=1 may not converge.
        non_pd = np.array([
            [1.0, 0.99, 0.99],
            [0.99, 1.0, -0.99],
            [0.99, -0.99, 1.0],
        ])
        # If 1 iteration is enough, this test is over-tight; loosen
        # by using a deliberately-non-converging eps=0.
        with pytest.raises(RuntimeError, match="max_iter"):
            nearest_pd(non_pd, eps=0.0, max_iter=1)
