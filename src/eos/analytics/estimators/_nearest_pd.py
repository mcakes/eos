"""nearest_pd — Higham (2002) Algorithm 3.3 for the nearest
positive-definite matrix in the Frobenius norm, with unit-diagonal
preservation for correlation-matrix inputs.

Used by domain/copulas/nmvm_multi.assemble_3asset to fix correlation
matrices stitched from independently fit pair ρ's that violate the
triangle-like determinant condition.
"""
from __future__ import annotations

import logging

import numpy as np

log = logging.getLogger(__name__)


_UNIT_DIAG_TOL = 1e-10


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

    Raises:
        ValueError if `matrix.ndim != 2` or non-square, or `max_iter <= 0`.
        RuntimeError if the algorithm does not converge within `max_iter`
            iterations.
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

    n = A.shape[0]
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
        # Project onto symmetric PSD via eigendecomp + clipping.
        evals, evecs = np.linalg.eigh((R + R.T) / 2.0)
        evals_clipped = np.maximum(evals, eps)
        X = (evecs * evals_clipped) @ evecs.T
        dS = X - R

        Y = X.copy()
        if has_unit_diag:
            np.fill_diagonal(Y, 1.0)

        # Convergence check.
        try:
            np.linalg.cholesky(Y + eps * np.eye(n))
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
        except np.linalg.LinAlgError:
            continue

    raise RuntimeError(
        f"nearest_pd did not converge within max_iter={max_iter} "
        f"iterations"
    )
