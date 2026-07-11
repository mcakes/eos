"""Tests for the MultivariateCopula Protocol in
eos.analytics.copulas.base."""
from __future__ import annotations

import numpy as np

from eos.analytics.copulas.base import BivariateCopula, MultivariateCopula
from eos.analytics.copulas.nmvm import MVMixingDistribution, NMVMCopula


def _mixing() -> MVMixingDistribution:
    return MVMixingDistribution(
        w_values=np.array([0.3, 1.0, 3.0]),
        pi_values=np.array([0.2, 0.7, 0.1]),
    )


class TestMultivariateCopulaProtocol:
    def test_runtime_checkable(self) -> None:
        # Bare object — should NOT satisfy.
        class _NotACopula:
            pass

        assert not isinstance(_NotACopula(), MultivariateCopula)

    def test_nmvm_copula_d2_satisfies_both_protocols(self) -> None:
        c = NMVMCopula(
            correlation=np.array([[1.0, 0.4], [0.4, 1.0]]),
            gamma=np.array([-0.5, -0.3]),
            mixing=_mixing(),
        )
        assert isinstance(c, BivariateCopula)
        assert isinstance(c, MultivariateCopula)
        assert c.d == 2

    def test_nmvm_copula_d3_satisfies_multivariate(self) -> None:
        rho = np.array([
            [1.0, 0.4, 0.2],
            [0.4, 1.0, 0.3],
            [0.2, 0.3, 1.0],
        ])
        c = NMVMCopula(
            correlation=rho, gamma=np.array([-0.5, -0.3, -0.4]),
            mixing=_mixing(),
        )
        assert isinstance(c, MultivariateCopula)
        assert c.d == 3

    def test_nmvm_copula_d4_satisfies_multivariate(self) -> None:
        rho = np.eye(4)
        c = NMVMCopula(
            correlation=rho, gamma=np.zeros(4),
            mixing=_mixing(),
        )
        assert isinstance(c, MultivariateCopula)
        assert c.d == 4

    def test_class_missing_sample_does_not_satisfy(self) -> None:
        class _NoSample:
            @property
            def d(self) -> int:
                return 3

            def logpdf(self, u: np.ndarray) -> np.ndarray:
                return np.zeros(u.shape[0])

        # Missing `sample` method.
        assert not isinstance(_NoSample(), MultivariateCopula)

    def test_class_missing_logpdf_does_not_satisfy(self) -> None:
        class _NoLogpdf:
            @property
            def d(self) -> int:
                return 3

            def sample(
                self, n: int, rng: np.random.Generator,
            ) -> np.ndarray:
                return np.zeros((n, 3))

        assert not isinstance(_NoLogpdf(), MultivariateCopula)

    def test_class_missing_d_does_not_satisfy(self) -> None:
        class _NoDProperty:
            def logpdf(self, u: np.ndarray) -> np.ndarray:
                return np.zeros(u.shape[0])

            def sample(
                self, n: int, rng: np.random.Generator,
            ) -> np.ndarray:
                return np.zeros((n, 3))

        assert not isinstance(_NoDProperty(), MultivariateCopula)


def test_public_exports_from_copulas_package() -> None:
    from eos.analytics.copulas import (
        MultivariateCopula as MultivariateCopula_pkg,
    )
    from eos.analytics.copulas import (
        NMVMJointFit as NMVMJointFit_pkg,
    )
    from eos.analytics.copulas import (
        assemble_3asset as assemble_3asset_pkg,
    )
    from eos.analytics.copulas import base as base_mod
    from eos.analytics.copulas import (
        fit_nmvm_joint as fit_nmvm_joint_pkg,
    )
    from eos.analytics.copulas import nmvm_multi as nm_mod
    assert MultivariateCopula_pkg is base_mod.MultivariateCopula
    assert NMVMJointFit_pkg is nm_mod.NMVMJointFit
    assert assemble_3asset_pkg is nm_mod.assemble_3asset
    assert fit_nmvm_joint_pkg is nm_mod.fit_nmvm_joint
