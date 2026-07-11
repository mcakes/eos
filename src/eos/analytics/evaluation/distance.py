"""Frobenius distance between two covariance matrices."""
from __future__ import annotations

import numpy as np
import pandas as pd


def frobenius_distance(predicted: pd.DataFrame, realized: pd.DataFrame) -> float:
    """||P - R||_F. Validates that both frames share the same index and columns."""
    if not predicted.index.equals(realized.index):
        raise ValueError("predicted and realized must share the same index")
    if not predicted.columns.equals(realized.columns):
        raise ValueError("predicted and realized must share the same columns")
    diff = predicted.to_numpy() - realized.to_numpy()
    return float(np.linalg.norm(diff, "fro"))
