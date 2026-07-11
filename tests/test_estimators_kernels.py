import numpy as np
import pytest

from eos.analytics.estimators._kernels import KERNEL_REGISTRY, parzen_weight


def test_parzen_at_zero_is_one() -> None:
    assert parzen_weight(0.0) == pytest.approx(1.0)


def test_parzen_at_one_is_zero() -> None:
    assert parzen_weight(1.0) == pytest.approx(0.0)


def test_parzen_at_half_is_one_quarter() -> None:
    # k(0.5) = 1 - 6*(0.25) + 6*(0.125) = 1 - 1.5 + 0.75 = 0.25
    assert parzen_weight(0.5) == pytest.approx(0.25)


def test_parzen_above_one_is_zero() -> None:
    assert parzen_weight(1.5) == pytest.approx(0.0)
    assert parzen_weight(10.0) == pytest.approx(0.0)


def test_parzen_non_negative_on_unit_interval() -> None:
    for x in np.linspace(0.0, 1.0, 101):
        assert parzen_weight(float(x)) >= 0.0


def test_kernel_registry_contains_parzen() -> None:
    assert "parzen" in KERNEL_REGISTRY
    assert KERNEL_REGISTRY["parzen"](0.5) == pytest.approx(0.25)


def test_kernel_registry_unknown_key_raises_on_lookup() -> None:
    with pytest.raises(KeyError):
        _ = KERNEL_REGISTRY["unknown_kernel"]
