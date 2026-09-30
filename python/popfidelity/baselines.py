from __future__ import annotations

import numpy as np
import pandas as pd

from . import _core
from .cells import Cells
from .pfs import score_groups
from .variants import DEFAULT, Variant


def _prediction(survey: Cells, kind: str, seed: int = 0) -> Cells:
    shares = np.asarray(_core.baseline(kind, survey.shares, seed))
    return Cells(survey.labels, survey.options, shares, None, survey.question)


def survey_center(survey: Cells) -> Cells:
    """Every cell predicted by the equal-weight survey centre: perfect centre, no variation, PFS
    0.
    """
    return _prediction(survey, "survey_center")


def leave_one_out(survey: Cells) -> Cells:
    """Every cell predicted by the mean of the other cells."""
    return _prediction(survey, "leave_one_out")


def uniform(survey: Cells) -> Cells:
    """Every cell predicted by the uniform distribution."""
    return _prediction(survey, "uniform")


def majority(survey: Cells) -> Cells:
    """Every cell predicted by all mass on its own modal answer (Meister et al., 2025)."""
    return _prediction(survey, "majority")


def permute_cells(survey: Cells, seed: int = 0) -> Cells:
    """The survey distributions shuffled across cells, breaking which cell holds which answers."""
    return _prediction(survey, "permute_cells", seed)


def above_null(score: float, null: float) -> float:
    """`(score - null) / (1 - null)`: zero at the null, one at perfect agreement."""
    return float(_core.above_null(score, null))


def null_scores(survey: Cells, variant: Variant = DEFAULT, seed: int = 0) -> pd.DataFrame:
    """The population-level scores of every null prediction of the survey."""
    predictions = {
        "survey_center": survey_center(survey),
        "uniform": uniform(survey),
        "majority": majority(survey),
        "permute_cells": permute_cells(survey, seed),
    }
    if len(survey) >= 2:
        predictions["leave_one_out"] = leave_one_out(survey)
    frames = [
        score_groups(survey, prediction, variant=variant, identity={"baseline": name})
        for name, prediction in predictions.items()
    ]
    return pd.concat(frames, ignore_index=True).drop(columns=["group", "level"])
