"""Numerical h-function machinery, for families with no closed form.

Both routines lean on the same fact: an h-function is a conditional CDF in
its target argument — continuous, non-decreasing, running 0 → 1. That is what
makes bisection safe here, and what makes the quadrature below a partial
integral of a density that must reach exactly 1 at the top of its range.
"""
from __future__ import annotations

from collections.abc import Callable

import numpy as np

from eos.analytics.copulas.base import Leg

# Keep evaluations off the copula boundary; several densities are unbounded
# at the corners.
H_EPS = 1e-10


def check_leg(given: str) -> None:
    if given not in ("a", "b"):
        raise ValueError(f"given must be 'a' or 'b'; got {given!r}")


def orient(
    u: np.ndarray, v: np.ndarray, given: Leg,
) -> tuple[np.ndarray, np.ndarray]:
    """Split (u, v) into (target, conditioning) for the requested direction.

    given="a" conditions on the first leg, so u is the conditioning value and
    v is the target; given="b" is the mirror image. Every h-function in the
    package routes through here, so the convention is defined in exactly one
    place and cannot drift between families.
    """
    check_leg(given)
    u_arr = np.asarray(u, dtype=float)
    v_arr = np.asarray(v, dtype=float)
    if given == "a":
        return v_arr, u_arr
    return u_arr, v_arr

# Gauss-Legendre nodes for `h_func_quadrature`. 128 lands within ~3e-6 of
# scipy's adaptive `quad` on the skew-t — three orders inside the 1e-3 tolerance
# the h-function battery holds every family to — while staying a single
# vectorised array evaluation, which `quad` cannot be.
_GL_NODES = 128


def _gauss_legendre(
    density: Callable[[np.ndarray, np.ndarray], np.ndarray],
    lo: np.ndarray,
    hi: np.ndarray,
    cond: np.ndarray,
    nodes: int,
) -> np.ndarray:
    """∫_lo^hi density(s, cond) ds, elementwise, one vectorised evaluation."""
    x_gl, w_gl = np.polynomial.legendre.leggauss(nodes)
    half = (hi[..., None] - lo[..., None]) / 2.0
    mid = (hi[..., None] + lo[..., None]) / 2.0
    s = mid + half * x_gl                                  # (..., nodes)
    values = density(s, np.broadcast_to(cond[..., None], s.shape))
    return np.asarray((values * w_gl * half).sum(axis=-1))


def h_func_quadrature(
    density: Callable[[np.ndarray, np.ndarray], np.ndarray],
    target: np.ndarray,
    conditioning: np.ndarray,
    *,
    nodes: int = _GL_NODES,
) -> np.ndarray:
    """h(t | c) = ∫₀^t density(s, c) ds, by fixed-order Gauss-Legendre.

    For families whose conditional CDF has no usable closed form. `density` must
    take arrays (s, c) of a common shape and return the copula density there.

    Gauss-Legendre rather than an adaptive rule because the nodes are interior:
    copula densities are frequently unbounded at the corners, and a rule that
    samples the endpoints would evaluate straight into the singularity. It also
    keeps the whole h-function one vectorised call instead of one adaptive
    integration per element.

    **Above t = ½ the complementary integral is taken instead**, h = 1 - ∫_t^1.
    Both give the same h in exact arithmetic, but not in floating point: for t
    near 1 the direct integral is a number near 1 carrying the rule's absolute
    error (~1e-6 here), which annihilates the survival quantity 1 - h that a
    caller near the upper corner actually wants — an upper-tail-dependence
    limit, or a vine's conditional inverse at extreme u. Integrating the small
    piece keeps *both* h and 1 - h relatively accurate. This is a real bug this
    guards, not a hypothetical: it is what made the upper-tail oracle in
    `test_copulas_tail_dependence.py` diverge on skew-t.
    """
    t = np.asarray(target, dtype=float)
    c = np.asarray(conditioning, dtype=float)
    t, c = np.broadcast_arrays(t, c)

    integral = np.empty(t.shape, dtype=float)
    near_zero = t <= 0.5

    if near_zero.any():
        integral[near_zero] = _gauss_legendre(
            density,
            np.full(t[near_zero].shape, H_EPS),
            t[near_zero],
            c[near_zero],
            nodes,
        )
    if (~near_zero).any():
        upper = ~near_zero
        integral[upper] = 1.0 - _gauss_legendre(
            density,
            t[upper],
            np.full(t[upper].shape, 1.0 - H_EPS),
            c[upper],
            nodes,
        )
    # An h-function is a CDF: clip float noise back into range.
    return np.clip(integral, 0.0, 1.0)


# 2^-60 ≈ 8.7e-19, comfortably below float64 resolution on [0, 1], so the
# bracket is exhausted rather than merely small. A fixed count also keeps the
# routine branch-free and vectorised — no per-element convergence bookkeeping.
_BISECT_ITERS = 60


def h_inv_bisect(
    h: Callable[[np.ndarray, np.ndarray], np.ndarray],
    p: np.ndarray,
    conditioning: np.ndarray,
    *,
    iters: int = _BISECT_ITERS,
) -> np.ndarray:
    """Invert a monotone h-function: return `target` with h(target, w) = p.

    `h(target, conditioning)` must be non-decreasing in `target`.

    Bisection rather than Newton or Brent: it cannot diverge and needs no
    derivative. The conditional densities here blow up at the corners, which
    is exactly where a Newton step would leap out of (0, 1).
    """
    p_arr = np.asarray(p, dtype=float)
    w_arr = np.asarray(conditioning, dtype=float)
    p_arr, w_arr = np.broadcast_arrays(p_arr, w_arr)

    lo = np.full(p_arr.shape, H_EPS)
    hi = np.full(p_arr.shape, 1.0 - H_EPS)
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        undershoots = h(mid, w_arr) < p_arr
        lo = np.where(undershoots, mid, lo)
        hi = np.where(undershoots, hi, mid)
    return 0.5 * (lo + hi)
