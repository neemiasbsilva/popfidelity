from __future__ import annotations

from typing import Any, Literal

import numpy as np

from . import _core
from ._arrays import vector

IccModel = Literal["oneway", "consistency", "agreement"]

Level = Literal["nominal", "ordinal", "interval", "ratio"]


def _table(values: Any) -> np.ndarray:
    array = np.ascontiguousarray(np.asarray(values, dtype=np.float64))
    if array.ndim != 2:
        raise ValueError("expected a two-dimensional table")
    return array


def icc(ratings: Any, model: IccModel = "agreement", *, average: bool = False) -> float:
    """Intraclass correlation of a subjects-by-runs table (Shrout and Fleiss, 1979; McGraw and Wong,
    1996).
    """
    return float(_core.icc(_table(ratings), model, average))


def cronbach_alpha(scores: Any) -> float:
    """Cronbach's alpha of a respondents-by-items table (Cronbach, 1951)."""
    return float(_core.cronbach_alpha(_table(scores)))


def spearman_brown(reliability: float, factor: float = 2.0) -> float:
    """Reliability of a measure `factor` times as long (Spearman, 1910; Brown, 1910)."""
    return float(_core.spearman_brown(reliability, factor))


def krippendorff_alpha(data: Any, level: Level = "ordinal") -> float:
    """Krippendorff's alpha of a units-by-coders table with NaN for missing codes (Krippendorff,
    1970).
    """
    return float(_core.krippendorff_alpha(_table(data), level))


def fleiss_kappa(counts: Any) -> float:
    """Fleiss' kappa from a subjects-by-categories table of rater counts (Fleiss, 1971)."""
    return float(_core.fleiss_kappa(_table(counts)))


def noise_to_signal(seed_sd: float, prompt_sd: float, signal_sd: float) -> float:
    """`(sd_seed + sd_prompt) / sd_signal`; above one the signal is lost in noise (Nguyen and Ahmad,
    2026).
    """
    return float(_core.noise_to_signal(seed_sd, prompt_sd, signal_sd))


def mismatch_rate(first: Any, second: Any) -> float:
    """Share of items whose two answer indices differ, such as first-token versus text (Wang et al.,
    2024).
    """
    left = np.ascontiguousarray(np.asarray(first, dtype=np.int64))
    right = np.ascontiguousarray(np.asarray(second, dtype=np.int64))
    return float(_core.mismatch_rate(left, right))


def run_spread(values: Any) -> tuple[float, float]:
    """Mean and sample SD of repeated run values."""
    array = vector(values)
    return float(array.mean()), float(array.std(ddof=1)) if array.size > 1 else float("nan")
