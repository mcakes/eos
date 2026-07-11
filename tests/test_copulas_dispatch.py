import numpy as np
import pytest

from eos.analytics.copulas._dispatch import (
    build_copula,
)
from eos.analytics.copulas.clayton import ClaytonCopula
from eos.analytics.copulas.clayton_180 import Clayton180Copula
from eos.analytics.copulas.gaussian import GaussianCopula
from eos.analytics.copulas.nmvm import MVMixingDistribution, NMVMCopula
from eos.analytics.copulas.skew_t import SkewTCopula
from eos.analytics.copulas.student_t import StudentTCopula


def test_build_gaussian() -> None:
    c = build_copula("gaussian", rho=0.5)
    assert isinstance(c, GaussianCopula)
    assert c.rho == 0.5


def test_build_student_t() -> None:
    c = build_copula("student_t", rho=0.5, df=5.0)
    assert isinstance(c, StudentTCopula)
    assert c.rho == 0.5
    assert c.df == 5.0


def test_build_clayton() -> None:
    c = build_copula("clayton", theta=2.0)
    assert isinstance(c, ClaytonCopula)
    assert c.theta == 2.0


def test_build_clayton_180() -> None:
    c = build_copula("clayton_180", theta=2.0)
    assert isinstance(c, Clayton180Copula)
    assert c.theta == 2.0


def test_build_skew_t() -> None:
    c = build_copula("skew_t", rho=0.5, alpha_a=1.0, alpha_b=-0.5, df=5.0)
    assert isinstance(c, SkewTCopula)
    assert c.rho == 0.5
    assert c.alpha_a == 1.0
    assert c.alpha_b == -0.5
    assert c.df == 5.0


def test_build_missing_required_kwarg_raises() -> None:
    with pytest.raises(ValueError, match="theta"):
        build_copula("clayton")
    with pytest.raises(ValueError, match="theta"):
        build_copula("clayton_180")
    with pytest.raises(ValueError, match="df"):
        build_copula("student_t", rho=0.5)
    with pytest.raises(ValueError, match="alpha"):
        build_copula("skew_t", rho=0.5, df=5.0)
    with pytest.raises(ValueError, match="rho"):
        build_copula("gaussian")


def test_build_unknown_kind_raises() -> None:
    with pytest.raises(ValueError, match="kind"):
        build_copula("bogus", rho=0.5)  # type: ignore[arg-type]


class TestBuildNmvm:
    def _mixing(self) -> MVMixingDistribution:
        return MVMixingDistribution(
            w_values=np.array([0.3, 1.0, 3.0]),
            pi_values=np.array([0.2, 0.7, 0.1]),
        )

    def test_build_nmvm_success(self) -> None:
        c = build_copula(
            "nmvm",
            correlation=np.array([[1.0, 0.4], [0.4, 1.0]]),
            gamma=np.array([-0.5, -0.3]),
            mixing=self._mixing(),
        )
        assert isinstance(c, NMVMCopula)

    def test_build_nmvm_requires_correlation(self) -> None:
        with pytest.raises(ValueError, match="correlation"):
            build_copula(
                "nmvm",
                gamma=np.array([-0.5, -0.3]),
                mixing=self._mixing(),
            )

    def test_build_nmvm_requires_gamma(self) -> None:
        with pytest.raises(ValueError, match="gamma"):
            build_copula(
                "nmvm",
                correlation=np.array([[1.0, 0.4], [0.4, 1.0]]),
                mixing=self._mixing(),
            )

    def test_build_nmvm_requires_mixing(self) -> None:
        with pytest.raises(ValueError, match="mixing"):
            build_copula(
                "nmvm",
                correlation=np.array([[1.0, 0.4], [0.4, 1.0]]),
                gamma=np.array([-0.5, -0.3]),
            )
