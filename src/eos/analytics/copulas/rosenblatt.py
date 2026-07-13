"""Rosenblatt transform and its inverse, built on the copula h-functions.

The transform maps a sample from a copula C onto independent uniforms:

    z_1 = u_1
    z_2 = C_{2|1}(u_2 | u_1) = h(u_2 | u_1)

and the inverse runs it backwards, turning independent uniforms into a draw
from C. Two uses, one primitive:

- **Simulation.** `inverse_rosenblatt` is the conditional-inverse sampler —
  step 4 of Luján (2022) Algorithm 3.6, which is how the multi-asset pricing
  model couples its assets.
- **Goodness of fit.** Under the null that the data really came from C, the
  output of `rosenblatt` is i.i.d. Uniform(0,1)^d. Any uniformity test then
  becomes a test of the copula — which is the standard way to check a density
  forecast's dependence structure, and something the repo could not do before.

Bivariate for now. The d-dimensional version needs the general k-th
conditional (Luján Prop 3.9 at k > 2), which the NMVM copula has in closed
form but the other families do not.
"""
from __future__ import annotations

import numpy as np

from eos.analytics.copulas.base import BivariateCopula


def _as_pairs(uv: np.ndarray) -> np.ndarray:
    arr = np.asarray(uv, dtype=float)
    if arr.ndim != 2 or arr.shape[1] != 2:
        raise ValueError(f"uv must have shape (n, 2); got {arr.shape}")
    if arr.size and (
        np.nanmin(arr) < 0.0 or np.nanmax(arr) > 1.0
    ):
        raise ValueError("uv entries must lie in [0, 1]")
    return arr


def rosenblatt(
    copula: BivariateCopula, uv: np.ndarray,
) -> np.ndarray:
    """Map copula draws to independent uniforms.

    `uv` is (n, 2) on [0, 1]². Returns (n, 2) whose columns are independent
    Uniform(0,1) *if and only if* `uv` was drawn from `copula` — which is what
    makes this a test.

    The first column passes through untouched: z_1 = u_1 is already uniform,
    and there is nothing to condition it on.
    """
    pairs = _as_pairs(uv)
    u, v = pairs[:, 0], pairs[:, 1]
    z2 = copula.h_func(u, v, given="a")     # P(V ≤ v | U = u)
    return np.column_stack([u, z2])


def inverse_rosenblatt(
    copula: BivariateCopula, z: np.ndarray,
) -> np.ndarray:
    """Map independent uniforms to copula draws — the sampler.

    `z` is (n, 2) of independent uniforms. Returns (n, 2) distributed as
    `copula`. Exactly inverts `rosenblatt`.
    """
    pairs = _as_pairs(z)
    z1, z2 = pairs[:, 0], pairs[:, 1]
    v = copula.h_inv(z2, z1, given="a")
    return np.column_stack([z1, v])
