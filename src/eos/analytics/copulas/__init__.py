"""Bivariate copula models for pairwise joint density forecasting."""

from eos.analytics.copulas._dispatch import CopulaKind, build_copula
from eos.analytics.copulas.base import BivariateCopula, MultivariateCopula
from eos.analytics.copulas.clayton import (
    ClaytonCopula,
    ClaytonCopulaRecursionFit,
    fit_clayton_copula_recursion,
)
from eos.analytics.copulas.clayton_180 import (
    Clayton180Copula,
    fit_clayton_180_copula_recursion,
)
from eos.analytics.copulas.gaussian import (
    GaussianCopula,
    GaussianCopulaRecursionFit,
    fit_gaussian_copula_recursion,
)
from eos.analytics.copulas.nmvm import (
    MVMixingDistribution,
    NMVMCopula,
    NMVMStaticFit,
    fit_nmvm_static,
)
from eos.analytics.copulas.nmvm_multi import (
    NMVMJointFit,
    assemble_3asset,
    fit_nmvm_joint,
)
from eos.analytics.copulas.skew_t import (
    SkewTCopula,
    SkewTCopulaRecursionFit,
    fit_skew_t_copula_recursion,
)
from eos.analytics.copulas.student_t import (
    StudentTCopula,
    StudentTCopulaRecursionFit,
    fit_student_t_copula_recursion,
)

__all__ = [  # noqa: RUF022 — grouped by copula family, not alphabetical
    # Protocol + dispatch
    "BivariateCopula",
    "MultivariateCopula",
    "CopulaKind",
    "build_copula",
    # Gaussian
    "GaussianCopula",
    "GaussianCopulaRecursionFit",
    "fit_gaussian_copula_recursion",
    # Student-t
    "StudentTCopula",
    "StudentTCopulaRecursionFit",
    "fit_student_t_copula_recursion",
    # Skew-t
    "SkewTCopula",
    "SkewTCopulaRecursionFit",
    "fit_skew_t_copula_recursion",
    # Clayton (0°)
    "ClaytonCopula",
    "ClaytonCopulaRecursionFit",
    "fit_clayton_copula_recursion",
    # Clayton (180°)
    "Clayton180Copula",
    "fit_clayton_180_copula_recursion",
    # NMVM (static, d-generic)
    "MVMixingDistribution",
    "NMVMCopula",
    "NMVMStaticFit",
    "fit_nmvm_static",
    # NMVM multi-pair joint fitter
    "NMVMJointFit",
    "assemble_3asset",
    "fit_nmvm_joint",
]
