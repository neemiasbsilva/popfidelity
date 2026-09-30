from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd

from . import _core
from ._arrays import matrix, vector
from ._types import FloatArray
from .metrics import distance


def _span_positions(options: int, positions: Any) -> list[float]:
    if positions is None:
        return [float(index) for index in range(options)]
    return [float(value) for value in positions]


def opinionqa_alignment(human: Any, model: Any, positions: Any = None) -> FloatArray:
    """OpinionQA alignment per row: `1 - W1 / (N - 1)` on the ordinal scale (Santurkar et al.,
    2023).
    """
    reference = matrix(human)
    spots = _span_positions(reference.shape[1], positions)
    return 1.0 - distance(reference, model, "normalised_wasserstein", positions=spots)


def opinionqa_representativeness(pairs: Sequence[tuple[Any, Any] | tuple[Any, Any, Any]]) -> float:
    """OpinionQA representativeness: alignment averaged over questions, each `(human, model[,
    positions])`.
    """
    values = []
    for pair in pairs:
        human, model, *rest = pair
        values.append(float(opinionqa_alignment(human, model, rest[0] if rest else None).mean()))
    return float(np.mean(values))


def opinionqa_steerability(
    human: Sequence[Any], steered: Sequence[Any], positions: Sequence[Any] | None = None
) -> float:
    """OpinionQA steerability: per question the best alignment over steering prompts, then the
    mean.
    """
    values = []
    for index, (reference, candidates) in enumerate(zip(human, steered, strict=True)):
        spots = None if positions is None else positions[index]
        target = vector(reference)
        values.append(
            _core.steerability(target, matrix(candidates), _span_positions(len(target), spots))
        )
    return float(np.mean(values))


def opinionqa_consistency(alignment: pd.DataFrame) -> tuple[str, float]:
    """OpinionQA consistency from a topics-by-groups alignment table: the best group and how often
    it wins.
    """
    best, share = _core.consistency(alignment.to_numpy(dtype=np.float64))
    return str(alignment.columns[best]), share


def globalopinionqa_similarity(human: Any, model: Any, base: float = 2.0) -> FloatArray:
    """GlobalOpinionQA similarity per row: `1 - JS distance` (Durmus et al., 2024); the log base is
    a choice.
    """
    return 1.0 - distance(human, model, "js_distance", base=base)


def meister_alignment(human: Any, model: Any) -> dict[str, float]:
    """Mean total variation over groups and questions with its uniform and majority baselines
    (Meister et al., 2025).
    """
    reference = matrix(human)
    return {
        "total_variation": float(distance(reference, model, "total_variation").mean()),
        "uniform_baseline": float(_core.reference_baseline("uniform", reference).mean()),
        "majority_baseline": float(_core.reference_baseline("majority", reference).mean()),
    }


def simbench_score(human: Any, model: Any, *, per_item: bool = False) -> float:
    """SimBench score `100 (1 - TVD / TVD_uniform)` against the dataset-mean uniform distance (Hu et
    al., 2026).
    """
    reference = matrix(human)
    model_tvd = distance(reference, model, "total_variation")
    uniform_tvd = _core.reference_baseline("uniform", reference)
    return float(_core.simbench_score(model_tvd, uniform_tvd, per_item))


def subpop_distance(human: Any, model: Any) -> FloatArray:
    """SubPOP's unnormalised Wasserstein distance per row (Suh et al., 2025)."""
    return distance(human, model, "emd")


def subpop_noise_floor(human: Any, respondents: int, *, draws: int = 1000, seed: int = 0) -> float:
    """Mean distance between a human distribution and its multinomial resamples: SubPOP's lower
    bound.
    """
    return float(_core.resampling_floor(vector(human), respondents, draws, seed))


def relative_improvement(model: float, zero_shot: float, floor: float) -> float:
    """Share of the gap from a zero-shot distance to the human noise floor that a model closes."""
    gap = zero_shot - floor
    return float("nan") if gap == 0 else (zero_shot - model) / gap


def threshold_curve(distances: Any, thresholds: Any = None) -> pd.DataFrame:
    """Share of questions whose distance is within each threshold (Zhao et al., 2024)."""
    points = np.round(np.arange(0.0, 1.0001, 0.05), 2) if thresholds is None else vector(thresholds)
    shares = _core.threshold_curve(
        vector(distances), np.ascontiguousarray(points, dtype=np.float64)
    )
    return pd.DataFrame({"threshold": points, "share_within": shares})


def a_bias(label_shares: Any) -> float:
    """A-bias `|P(label A) - 1/k|` of answers under randomised option order (Dominguez-Olmedo et
    al., 2024).
    """
    shares = vector(label_shares)
    return float(abs(shares[0] - 1.0 / len(shares)))
