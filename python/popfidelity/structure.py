from __future__ import annotations

from typing import Any, Literal

import numpy as np
import pandas as pd

from . import _core, _threads
from ._arrays import vector
from .cells import Cells, align
from .metrics import pairwise

Method = Literal["spearman", "pearson", "kendall"]

Alternative = Literal["greater", "less", "two-sided"]

BANDS: tuple[str, ...] = ("very good", "good", "mediocre", "bad", "very bad")


def mantel(
    first: Any,
    second: Any,
    *,
    method: Method = "spearman",
    permutations: int = 999,
    alternative: Alternative = "greater",
    seed: int = 0,
    threads: int | None = None,
) -> dict[str, float]:
    """Mantel test of two condensed distance matrices on the same cells, permuting cells (Mantel,
    1967).
    """
    return dict(
        _core.mantel(
            vector(first),
            vector(second),
            method,
            permutations,
            alternative,
            seed,
            _threads.resolve(threads),
        )
    )


def structure_test(
    survey: Cells,
    model: Cells,
    *,
    method: Method = "spearman",
    permutations: int = 999,
    alternative: Alternative = "greater",
    seed: int = 0,
    threads: int | None = None,
) -> dict[str, float]:
    """The pairwise-distance correlation of PFS structure with a Mantel permutation p-value
    instead of the naive t test.
    """
    survey, model = align(survey, model)
    return mantel(
        pairwise(survey),
        pairwise(model),
        method=method,
        permutations=permutations,
        alternative=alternative,
        seed=seed,
        threads=threads,
    )


def correlation(first: Any, second: Any, method: Method = "spearman") -> tuple[float, float]:
    """A correlation and its two-sided t-test p-value; Kendall's tau-b has no p-value here."""
    statistic, p_value = _core.correlation(method, vector(first), vector(second))
    return statistic, p_value


def quality_bands(errors: Any) -> list[str]:
    """Boelaert et al.'s labels for cell errors, right-closed at 0.05, 0.10, 0.15 and 0.30."""
    return list(_core.quality_bands(vector(errors)))


def quality_table(survey: Cells, model: Cells) -> pd.DataFrame:
    """Percentage of cells in each quality band, the Machine Bias summary."""
    survey, model = align(survey, model)
    labels = quality_bands(_core.cell_errors(survey.shares, model.shares))
    counts = pd.Series(labels).value_counts().reindex(list(BANDS), fill_value=0)
    return pd.DataFrame(
        {"quality_band": list(BANDS), "percent": 100.0 * counts.to_numpy() / max(len(labels), 1)}
    )


def rank_average(values: Any) -> np.ndarray:
    """Average ranks starting at one, as `scipy.stats.rankdata` gives them."""
    return np.asarray(_core.rank_average(vector(values)))
