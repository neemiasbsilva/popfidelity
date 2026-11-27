from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from . import _core, _threads
from ._arrays import vector
from .cells import Cells, align
from .pfs import score
from .variants import DEFAULT, Variant

TIE_TOLERANCE = 1e-12

METRICS: tuple[str, ...] = (
    "e_mean_nemd",
    "adaptability_ratio",
    "rho_structure",
    "rho_orientation",
    "c_center_nemd",
    "score_accuracy",
    "score_adaptability",
    "score_structure",
    "score_center",
    "pfs",
)


def _draws(
    kind: str,
    survey: Cells,
    model: Cells,
    variant: Variant,
    draws: int,
    seed: int,
    threads: int | None,
) -> dict[str, np.ndarray]:
    survey, model = align(survey, model)
    return dict(
        _core.resampled_scores(
            kind,
            survey.shares,
            model.shares,
            survey.counts,
            variant.spec(),
            draws,
            seed,
            _threads.resolve(threads),
        )
    )


def bootstrap(
    survey: Cells,
    model: Cells,
    variant: Variant = DEFAULT,
    *,
    draws: int = 1000,
    seed: int = 0,
    confidence: float = 0.95,
    threads: int | None = None,
) -> pd.DataFrame:
    """Percentile intervals from resampling cells with replacement; each draw is seeded on its
    own.
    """
    observed = score(survey, model, variant, threads=threads)
    values = _draws("bootstrap", survey, model, variant, draws, seed, threads)
    tail = 50.0 * (1.0 - confidence)
    rows = []
    for metric in METRICS:
        finite = values[metric][np.isfinite(values[metric])]
        low, high = np.percentile(finite, [tail, 100.0 - tail]) if finite.size else (np.nan, np.nan)
        rows.append(
            {
                "metric": metric,
                "estimate": observed[metric],
                "ci_low": float(low),
                "ci_high": float(high),
                "draws": int(finite.size),
            }
        )
    return pd.DataFrame(rows)


def bootstrap_difference(
    survey: Cells,
    first: Cells,
    second: Cells,
    variant: Variant = DEFAULT,
    *,
    draws: int = 1000,
    seed: int = 0,
    confidence: float = 0.95,
    threads: int | None = None,
) -> pd.DataFrame:
    """Percentile intervals for the score of `first` minus that of `second`. Every draw resamples
    the same cells for both models, so the difference is paired.
    """
    survey, first, second = align(survey, first, second)
    observed = score(survey, first, variant, threads=threads)
    baseline = score(survey, second, variant, threads=threads)
    top = _draws("bootstrap", survey, first, variant, draws, seed, threads)
    bottom = _draws("bootstrap", survey, second, variant, draws, seed, threads)
    tail = 50.0 * (1.0 - confidence)
    rows = []
    for metric in METRICS:
        change = top[metric] - bottom[metric]
        finite = change[np.isfinite(change)]
        low, high = np.percentile(finite, [tail, 100.0 - tail]) if finite.size else (np.nan, np.nan)
        rows.append(
            {
                "metric": metric,
                "estimate": observed[metric] - baseline[metric],
                "ci_low": float(low),
                "ci_high": float(high),
                "draws": int(finite.size),
            }
        )
    return pd.DataFrame(rows)


def permutation_null(
    survey: Cells,
    model: Cells,
    variant: Variant = DEFAULT,
    *,
    draws: int = 999,
    seed: int = 0,
    threads: int | None = None,
) -> pd.DataFrame:
    """Scores after shuffling model cells: the null of no cell correspondence, with one-sided
    p-values in which near-ties count as extreme.
    """
    observed = score(survey, model, variant, threads=threads)
    values = _draws("permutation", survey, model, variant, draws, seed, threads)
    rows = []
    for metric in METRICS:
        null = values[metric][np.isfinite(values[metric])]
        estimate = observed[metric]
        greater = metric not in {"e_mean_nemd", "c_center_nemd"}
        margin = TIE_TOLERANCE * max(1.0, abs(estimate))
        extreme = int(
            (null >= estimate - margin).sum() if greater else (null <= estimate + margin).sum()
        )
        rows.append(
            {
                "metric": metric,
                "observed": estimate,
                "null_mean": float(null.mean()) if null.size else np.nan,
                "null_sd": float(null.std(ddof=1)) if null.size > 1 else np.nan,
                "p_value": np.nan if np.isnan(estimate) else (extreme + 1) / (null.size + 1),
            }
        )
    return pd.DataFrame(rows)


def pooled_t_interval(deviations: Any, runs: Any, confidence: float = 0.95) -> np.ndarray:
    """Half-widths of t intervals from one deviation pooled over conditions by degrees of
    freedom.
    """
    return np.asarray(_core.pooled_t_interval(vector(deviations), vector(runs), confidence))


def mean_interval(values: Any, confidence: float = 0.95) -> tuple[float, float]:
    """Mean of a few run values and the half-width `t(1 - a/2, n - 1) s / sqrt(n)`."""
    centre, half = _core.mean_interval(vector(values), confidence)
    return float(centre), float(half)


def student_t_quantile(probability: float, freedom: float) -> float:
    """Quantile of Student's t distribution, computed in the core so Python and R agree."""
    return float(_core.student_t_ppf(probability, freedom))
