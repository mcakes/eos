import numpy as np
import pandas as pd
import pytest

from eos.analytics.evaluation.distance import frobenius_distance


def _mat(values: list[list[float]]) -> pd.DataFrame:
    return pd.DataFrame(values, index=["A", "B"], columns=["A", "B"])


def test_frobenius_zero_on_equal_matrices() -> None:
    m = _mat([[1.0, 0.5], [0.5, 1.0]])
    assert frobenius_distance(m, m) == 0.0


def test_frobenius_matches_numpy_norm() -> None:
    p = _mat([[1.0, 0.5], [0.5, 1.0]])
    r = _mat([[1.1, 0.4], [0.4, 0.9]])
    expected = float(np.linalg.norm(p.to_numpy() - r.to_numpy(), "fro"))
    assert frobenius_distance(p, r) == pytest.approx(expected)


def test_frobenius_symmetric_in_arguments() -> None:
    p = _mat([[1.0, 0.5], [0.5, 1.0]])
    r = _mat([[1.1, 0.4], [0.4, 0.9]])
    assert frobenius_distance(p, r) == pytest.approx(frobenius_distance(r, p))


def test_frobenius_rejects_misaligned_index() -> None:
    p = _mat([[1.0, 0.5], [0.5, 1.0]])
    r = pd.DataFrame(
        [[1.0, 0.5], [0.5, 1.0]], index=["A", "C"], columns=["A", "C"],
    )
    with pytest.raises(ValueError, match=r"index|columns"):
        frobenius_distance(p, r)
