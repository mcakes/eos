"""Copula-kind dispatch helpers used by pair forecasters."""
from __future__ import annotations

from typing import Literal

import numpy as np

from eos.analytics.copulas._pit import (
    psi_gaussian,
    psi_student_t,
)
from eos.analytics.copulas.base import BivariateCopula
from eos.analytics.copulas.clayton import ClaytonCopula
from eos.analytics.copulas.clayton_180 import Clayton180Copula
from eos.analytics.copulas.gaussian import GaussianCopula
from eos.analytics.copulas.nmvm import MVMixingDistribution, NMVMCopula
from eos.analytics.copulas.skew_t import SkewTCopula
from eos.analytics.copulas.student_t import StudentTCopula

CopulaKind = Literal[
    "gaussian", "student_t", "clayton", "clayton_180", "skew_t", "nmvm",
]


def build_copula(
    kind: CopulaKind,
    *,
    rho: float | None = None,
    df: float | None = None,
    theta: float | None = None,
    alpha_a: float | None = None,
    alpha_b: float | None = None,
    correlation: np.ndarray | None = None,
    gamma: np.ndarray | None = None,
    mixing: MVMixingDistribution | None = None,
    gamma_mode: Literal["vector", "scalar"] = "vector",
) -> BivariateCopula:
    if kind == "gaussian":
        if rho is None:
            raise ValueError("rho is required for gaussian copula")
        return GaussianCopula(rho=rho)
    if kind == "student_t":
        if rho is None:
            raise ValueError("rho is required for student_t copula")
        if df is None:
            raise ValueError("df is required for student_t copula")
        return StudentTCopula(rho=rho, df=df)
    if kind == "clayton":
        if theta is None:
            raise ValueError("theta is required for clayton copula")
        return ClaytonCopula(theta=theta)
    if kind == "clayton_180":
        if theta is None:
            raise ValueError("theta is required for clayton_180 copula")
        return Clayton180Copula(theta=theta)
    if kind == "skew_t":
        if rho is None:
            raise ValueError("rho is required for skew_t copula")
        if alpha_a is None or alpha_b is None:
            raise ValueError("alpha_a and alpha_b are required for skew_t copula")
        if df is None:
            raise ValueError("df is required for skew_t copula")
        return SkewTCopula(rho=rho, alpha_a=alpha_a, alpha_b=alpha_b, df=df)
    if kind == "nmvm":
        if correlation is None:
            raise ValueError("correlation is required for nmvm copula")
        if gamma is None:
            raise ValueError("gamma is required for nmvm copula")
        if mixing is None:
            raise ValueError("mixing is required for nmvm copula")
        return NMVMCopula(
            correlation=correlation, gamma=gamma,
            mixing=mixing, gamma_mode=gamma_mode,
        )
    raise ValueError(
        f"unknown copula kind {kind!r}; expected one of "
        f"'gaussian', 'student_t', 'clayton', 'clayton_180', 'skew_t', 'nmvm'"
    )


def psi_for(
    kind: CopulaKind, u: float, v: float, *,
    df: float | None = None,
    alpha_a: float | None = None,
    alpha_b: float | None = None,
) -> float:
    """Scalar version of the psi innovation for a single (u, v) point."""
    if kind in ("gaussian", "clayton", "clayton_180"):
        return float(psi_gaussian(np.array([u]), np.array([v]))[0])
    if kind == "student_t":
        if df is None:
            raise ValueError("df is required for student_t psi")
        return float(psi_student_t(np.array([u]), np.array([v]), df)[0])
    if kind == "skew_t":
        if df is None or alpha_a is None or alpha_b is None:
            raise ValueError("alpha_a, alpha_b, df all required for skew_t psi")
        from eos.analytics.copulas._pit import psi_skew_t
        return float(psi_skew_t(np.array([u]), np.array([v]), alpha_a, alpha_b, df)[0])
    raise ValueError(f"unknown copula kind {kind!r}")
