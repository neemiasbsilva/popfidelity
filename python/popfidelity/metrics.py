from __future__ import annotations

from typing import Any, Literal

import numpy as np
import pandas as pd

from . import _core
from ._arrays import matrix
from ._types import FloatArray

NAMES: tuple[str, ...] = tuple(_core.metric_names())


def distance(
    reference: Any,
    compared: Any,
    metric: str = "nemd",
    *,
    epsilon: float | None = None,
    base: float | None = None,
    bandwidth: float | None = None,
    positions: Any = None,
) -> FloatArray:
    """A distance or divergence between matching rows; one-row inputs broadcast. See `NAMES` and the
    registry.
    """
    return _core.distance(
        metric,
        matrix(reference),
        matrix(compared),
        epsilon,
        base,
        bandwidth,
        None if positions is None else [float(value) for value in positions],
    )


def pairwise(
    cells: Any,
    metric: str = "nemd",
    *,
    form: Literal["condensed", "square"] = "condensed",
    epsilon: float | None = None,
    base: float | None = None,
    bandwidth: float | None = None,
    positions: Any = None,
) -> FloatArray:
    """The metric between every pair of rows: scipy's condensed vector or the square matrix."""
    values = _core.pairwise(
        metric,
        matrix(cells),
        epsilon,
        base,
        bandwidth,
        None if positions is None else [float(value) for value in positions],
    )
    if form == "condensed":
        return values
    rows = matrix(cells).shape[0]
    square = np.zeros((rows, rows))
    upper = np.triu_indices(rows, k=1)
    square[upper] = values
    return square + square.T


def entropy(cells: Any, base: float = 2.0) -> FloatArray:
    """Shannon entropy of each row in the given log base."""
    return _core.entropy(matrix(cells), base)


def normalised_entropy(cells: Any) -> FloatArray:
    """Entropy of each row over its maximum `ln K` (Dominguez-Olmedo et al., 2024)."""
    return _core.rowwise_summary("normalised_entropy", matrix(cells))


def effective_categories(cells: Any) -> FloatArray:
    """Effective number of options `exp(H)` of each row (Hill, 1973)."""
    return _core.rowwise_summary("effective_categories", matrix(cells))


def collision(cells: Any) -> FloatArray:
    """Simpson's collision probability `sum p_k^2` of each row (Simpson, 1949)."""
    return _core.rowwise_summary("collision", matrix(cells))


def modal_concentration(cells: Any) -> FloatArray:
    """Share of the most common answer in each row (Ozkan, 2026)."""
    return _core.rowwise_summary("modal_concentration", matrix(cells))


def registry() -> pd.DataFrame:
    """Every catalogued measure with its family, tier, formula, origin and LLM-application
    references.
    """
    frame = pd.DataFrame(_core.metric_registry())
    frame["origin"] = frame["origin"].map(", ".join)
    frame["applied"] = frame["applied"].map(", ".join)
    return frame


def benchmarks() -> pd.DataFrame:
    """Benchmarks whose official scores the catalogue documents."""
    frame = pd.DataFrame(_core.benchmark_registry())
    if not frame.empty:
        frame["reference"] = frame["reference"].map(", ".join)
    return frame
