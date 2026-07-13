"""nearest_pd — Higham (2002) Algorithm 3.3 for the nearest
positive-definite matrix in the Frobenius norm, with unit-diagonal
preservation for correlation-matrix inputs.

Used by analytics/copulas/nmvm_multi.assemble_3asset to fix correlation
matrices stitched from independently fit pair ρ's that violate the
triangle-like determinant condition. Not needed on the `fit_nmvm_panel`
route, where Σ is PD by construction.
"""
from __future__ import annotations

import logging

import numpy as np

log = logging.getLogger(__name__)


_UNIT_DIAG_TOL = 1e-10


def _floor_eigenvalues(matrix: np.ndarray, eps: float) -> np.ndarray:
    """Nearest symmetric matrix (Frobenius) with all eigenvalues ≥ eps."""
    evals, evecs = np.linalg.eigh((matrix + matrix.T) / 2.0)
    return (evecs * np.maximum(evals, eps)) @ evecs.T


def _rescale_to_unit_diagonal(matrix: np.ndarray) -> np.ndarray:
    """D^{-1/2} A D^{-1/2} with D = diag(A). A congruence by a positive
    diagonal, so it preserves positive-definiteness exactly (Sylvester)
    while making the diagonal exactly 1."""
    scale = np.sqrt(np.diag(matrix))
    out = matrix / np.outer(scale, scale)
    np.fill_diagonal(out, 1.0)
    return out


def nearest_pd(
    matrix: np.ndarray, *,
    eps: float = 1e-8,
    max_iter: int = 100,
) -> np.ndarray:
    """Return the nearest positive-definite matrix to `matrix` in the
    Frobenius norm via Higham (2002) Algorithm 3.3.

    Fast path: if `matrix` is already PD after symmetrising, return
    the symmetrised form immediately.

    Unit-diagonal preservation: if `diag(matrix) ≈ 1` (correlation
    case), the output has exactly unit diagonal.

    Postcondition: the returned matrix passes `np.linalg.cholesky`. This
    is the whole contract — callers such as NMVMCopula validate with a
    bare Cholesky, so returning a merely-PSD matrix would hand them
    something they reject.

    Raises:
        ValueError if `matrix.ndim != 2` or non-square, or `max_iter <= 0`.
        RuntimeError if the result cannot be made strictly PD.
    """
    A = np.asarray(matrix, dtype=float)
    if A.ndim != 2:
        raise ValueError(f"matrix must be 2-D; got ndim={A.ndim}")
    if A.shape[0] != A.shape[1]:
        raise ValueError(
            f"matrix must be square; got shape {A.shape}"
        )
    if max_iter <= 0:
        raise ValueError(f"max_iter must be > 0; got {max_iter}")

    has_unit_diag = np.allclose(np.diag(A), 1.0, atol=_UNIT_DIAG_TOL)

    # Symmetrise (cheap; handles asymmetric inputs).
    B = (A + A.T) / 2.0

    # Fast path: if already strictly PD (after symmetrisation), return.
    # Note: we check B directly (no eps shift) so that PSD-singular matrices
    # — which pass Cholesky(B + eps*I) but are not themselves PD — are
    # correctly routed through the iterative projection.
    try:
        np.linalg.cholesky(B)
        return B
    except np.linalg.LinAlgError:
        pass

    X = B.copy()
    Y = B.copy()
    dS = np.zeros_like(A)
    for iteration in range(max_iter):
        R = Y - dS
        X = _floor_eigenvalues(R, eps)
        dS = X - R

        Y = X.copy()
        if has_unit_diag:
            # Restoring the diagonal can undo the eigenvalue floor, which is
            # exactly why the check below must test Y itself rather than a
            # ridge-shifted Y + eps·I: the shift would mask an eigenvalue
            # that has been pushed back below zero, and we return Y.
            np.fill_diagonal(Y, 1.0)

        try:
            np.linalg.cholesky(Y)
        except np.linalg.LinAlgError:
            continue
        log.debug(
            "nearest_pd.converged",
            extra={
                "iter": iteration + 1,
                "frobenius_correction": float(
                    np.linalg.norm(Y - B, ord="fro"),
                ),
            },
        )
        return Y

    # Falling out of the loop is not a failure. Higham converges to the
    # nearest *correlation* matrix, and for a badly indefinite input that
    # matrix is singular — an eigenvalue sitting at exactly 0, which strict
    # PD approaches but never attains. Finish the job explicitly: floor the
    # eigenvalues, then rescale back to unit diagonal (a congruence, so the
    # floor survives it).
    Y = _floor_eigenvalues(Y, eps)
    if has_unit_diag:
        Y = _rescale_to_unit_diagonal(Y)
    try:
        np.linalg.cholesky(Y)
    except np.linalg.LinAlgError as exc:
        raise RuntimeError(
            f"nearest_pd could not produce a strictly PD matrix after "
            f"max_iter={max_iter} iterations and an eigenvalue floor at "
            f"eps={eps}: {exc}"
        ) from exc
    log.debug(
        "nearest_pd.floored",
        extra={
            "eps": eps,
            "frobenius_correction": float(np.linalg.norm(Y - B, ord="fro")),
        },
    )
    return Y
