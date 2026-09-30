from __future__ import annotations

from typing import Any

import numpy as np

from ._types import FloatArray
from .cells import Cells


def matrix(value: Any) -> FloatArray:
    if isinstance(value, Cells):
        return value.shares
    array = np.asarray(value, dtype=np.float64)
    if array.ndim == 1:
        array = array[np.newaxis, :]
    if array.ndim != 2:
        raise ValueError("expected one distribution or a matrix with one distribution per row")
    return np.ascontiguousarray(array)


def vector(value: Any) -> FloatArray:
    return np.ascontiguousarray(np.asarray(value, dtype=np.float64).reshape(-1))
