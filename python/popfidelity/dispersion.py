from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from . import _core
from ._arrays import matrix
from ._types import FloatArray
from .cells import Cells, align
from .facets import Facets
from .metrics import distance, effective_categories, entropy, modal_concentration


def _positions(cells: Cells, positions: Any) -> list[float]:
    if positions is None:
        return [float(index) for index in range(len(cells.options))]
    return [float(value) for value in positions]


def _pooled(cells: Cells) -> FloatArray:
    if cells.counts is None:
        return np.asarray(cells.shares.mean(axis=0), dtype=np.float64)
    weights = cells.counts / cells.counts.sum()
    return np.asarray(weights @ cells.shares, dtype=np.float64)


def sd_ratio(survey: Cells, model: Cells, positions: Any = None, *, within: bool = False) -> float:
    """Model answer SD over survey answer SD, pooled or averaged within cells (Bisbee et al.,
    2024).
    """
    survey, model = align(survey, model)
    spots = _positions(survey, positions)
    if within:
        return float(distance(survey, model, "sd_ratio", positions=spots).mean())
    pooled_survey = _pooled(survey)
    pooled_model = _pooled(Cells(model.labels, model.options, model.shares, survey.counts))
    return float(distance(pooled_survey, pooled_model, "sd_ratio", positions=spots)[0])


def normalised_variance(cells: Cells, positions: Any = None) -> FloatArray:
    """Answer variance over the squared scale range, per cell (Williams et al., 2026)."""
    return _core.normalised_variance(cells.shares, _positions(cells, positions))


def _level_means(cells: Cells, facets: Facets, family: str) -> tuple[list[str], FloatArray]:
    known = facets.for_cells(cells.labels)
    chosen = next((item for item in known.families if item.name == family), None)
    if chosen is None:
        raise ValueError(f"no facet family {family!r}")
    levels: list[str] = []
    rows: list[FloatArray] = []
    for level in chosen.levels:
        mask = np.array([value == level for value in chosen.assignment])
        if mask.any():
            levels.append(level)
            rows.append(cells.shares[mask].mean(axis=0))
    return levels, np.vstack(rows)


def gap_inflation(
    survey: Cells, model: Cells, facets: Facets, family: str, *, from_option: int
) -> dict[str, float]:
    """Model between-level gap in the share answering at or above an option over the survey gap
    (Chen et al., 2026).
    """
    survey, model = align(survey, model)
    _, survey_levels = _level_means(survey, facets, family)
    _, model_levels = _level_means(model, facets, family)
    survey_gap, model_gap, ratio = _core.gap_inflation(survey_levels, model_levels, from_option)
    return {"survey_gap": survey_gap, "model_gap": model_gap, "gap_inflation": ratio}


def diversity_ratios(survey: Cells, model: Cells) -> dict[str, float]:
    """Entropy, effective-category and collision ratios of the pooled model over the pooled survey
    answers.
    """
    survey, model = align(survey, model)
    pooled_survey = _pooled(survey)[np.newaxis, :]
    pooled_model = _pooled(Cells(model.labels, model.options, model.shares, survey.counts))[
        np.newaxis, :
    ]
    collision_survey = float((pooled_survey**2).sum())
    collision_model = float((pooled_model**2).sum())
    return {
        "entropy_ratio": float(entropy(pooled_model)[0] / entropy(pooled_survey)[0]),
        "effective_categories_ratio": float(
            effective_categories(pooled_model)[0] / effective_categories(pooled_survey)[0]
        ),
        "collision_ratio": collision_model / collision_survey,
    }


def support_collapse(survey: Cells, model: Cells, *, threshold: float = 0.0) -> pd.DataFrame:
    """Per cell, options the model never gives and the survey share on them (Doudkin, 2026)."""
    survey, model = align(survey, model)
    options, prevalence = _core.support_collapse(survey.shares, model.shares, threshold)
    return pd.DataFrame(
        {
            "cell_id": list(survey.labels),
            "collapsed_options": options.astype(np.int64),
            "unexpressed_prevalence": prevalence,
        }
    )


def modal_collapse(survey: Cells, model: Cells, *, margin: float = 0.15) -> pd.DataFrame:
    """Per cell, modal concentration of each side and whether the model exceeds the survey by
    `margin` (Ozkan, 2026).
    """
    survey, model = align(survey, model)
    survey_mode = modal_concentration(survey)
    model_mode = modal_concentration(model)
    return pd.DataFrame(
        {
            "cell_id": list(survey.labels),
            "survey_concentration": survey_mode,
            "model_concentration": model_mode,
            "collapsed": model_mode - survey_mode > margin,
        }
    )


def stereotyping(survey: Cells, model: Cells, positions: Any = None) -> dict[str, float]:
    """Between-cell variance shares and Cramer's V, model minus survey (Chen et al., 2026); needs
    counts.
    """
    survey, model = align(survey, model)
    if survey.counts is None or model.counts is None:
        raise ValueError("both sides need answer counts per cell")
    spots = _positions(survey, positions)
    eta_survey = _core.eta_squared(survey.shares, survey.counts, spots)
    eta_model = _core.eta_squared(model.shares, model.counts, spots)
    _, _, v_survey = _core.association(survey.shares, survey.counts)
    _, _, v_model = _core.association(model.shares, model.counts)
    return {
        "eta_squared_survey": eta_survey,
        "eta_squared_model": eta_model,
        "delta_eta_squared": eta_model - eta_survey,
        "cramers_v_survey": v_survey,
        "cramers_v_model": v_model,
        "delta_cramers_v": v_model - v_survey,
    }


def association(cells: Cells) -> dict[str, float]:
    """Pearson's chi-square test of independence between cells and answers, with Cramer's V."""
    if cells.counts is None:
        raise ValueError("the cells need answer counts")
    statistic, p_value, cramers_v = _core.association(cells.shares, cells.counts)
    return {"chi_square": statistic, "p_value": p_value, "cramers_v": cramers_v}


def collapsed_rows(cells: Any) -> FloatArray:
    """Each row's modal share, a quick view of mode collapse."""
    return modal_concentration(matrix(cells))
