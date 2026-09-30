from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd

from .cells import Cells
from .errors import SpecError
from .questions import Question

MIN_VALID_ANSWERS = 20


def _cells_from_rows(
    cells: pd.Series,
    rows: np.ndarray,
    weights: np.ndarray | None,
    question: Question,
) -> Cells:
    valid = ~np.isnan(rows).any(axis=1)
    labels = cells.astype(str).to_numpy()[valid]
    values = rows[valid]
    weight = np.ones(len(values)) if weights is None else weights[valid]
    frame = pd.DataFrame(values * weight[:, None], columns=list(question.labels))
    frame["__cell"] = labels
    frame["__weight"] = weight
    frame["__count"] = 1.0
    grouped = frame.groupby("__cell", sort=True)
    totals = grouped[list(question.labels)].sum()
    weight_totals = grouped["__weight"].sum()
    shares = totals.to_numpy(dtype=np.float64) / weight_totals.to_numpy(dtype=np.float64)[:, None]
    return Cells(
        labels=tuple(str(label) for label in totals.index),
        options=question.labels,
        shares=shares,
        counts=grouped["__count"].sum().to_numpy(dtype=np.float64),
        question=question.id,
    )


def _one_hot(indices: Sequence[int | None], options: int) -> np.ndarray:
    rows = np.full((len(indices), options), np.nan)
    for row, index in enumerate(indices):
        if index is not None:
            rows[row] = 0.0
            rows[row, index] = 1.0
    return rows


def survey_cells(
    respondents: pd.DataFrame,
    question: Question,
    *,
    cell: str = "cell_id",
    answer: str | None = None,
    weight: str | None = None,
) -> Cells:
    """Each cell's survey answer shares: one-hot answers in option order, averaged over valid
    answers.
    """
    column = answer or question.id
    for required in (cell, column):
        if required not in respondents.columns:
            raise SpecError(f"respondents have no {required!r} column")
    indices = [question.label_index(value) for value in respondents[column].tolist()]
    weights = None if weight is None else respondents[weight].to_numpy(dtype=np.float64)
    return _cells_from_rows(
        respondents[cell], _one_hot(indices, len(question.options)), weights, question
    )


def fa_cells(
    answers: pd.DataFrame,
    respondents: pd.DataFrame,
    question: Question,
    *,
    cell: str = "cell_id",
    respondent: str = "respondent_id",
    answer: str = "answer",
) -> Cells:
    """Each cell's full-answer shares: parsed answers joined to respondents, averaged over valid
    answers.
    """
    if answers[respondent].duplicated().any():
        raise SpecError("a respondent has more than one full answer")
    keyed = answers.set_index(answers[respondent].astype(str))[answer]
    matched = keyed.reindex(respondents[respondent].astype(str)).tolist()
    indices: list[int | None] = []
    for value in matched:
        text = question.normalise(value)
        if text is None:
            indices.append(None)
            continue
        found = question.canonical_index(text)
        if found is None:
            raise SpecError(f"{question.id}: {value!r} is not a canonical answer")
        indices.append(found)
    return _cells_from_rows(
        respondents[cell], _one_hot(indices, len(question.options)), None, question
    )


def ntp_cells(
    profiles: pd.DataFrame,
    respondents: pd.DataFrame,
    question: Question,
    *,
    cell: str = "cell_id",
    profile: str = "profile_id",
    columns: Sequence[str] | None = None,
) -> Cells:
    """Each cell's next-token shares: every respondent takes its profile's distribution, averaged
    per cell.
    """
    names = list(columns) if columns is not None else list(question.labels)
    if profiles[profile].duplicated().any():
        raise SpecError("a profile has more than one next-token distribution")
    table = profiles.set_index(profiles[profile].astype(str))[names]
    matched = table.reindex(respondents[profile].astype(str)).to_numpy(dtype=np.float64)
    return _cells_from_rows(respondents[cell], matched, None, question)


def retain(
    survey: Cells,
    models: Mapping[str, Cells],
    *,
    min_valid: int = MIN_VALID_ANSWERS,
) -> tuple[Cells, dict[str, Cells]]:
    """The cells kept for scoring: present in the survey and with `min_valid` valid answers in every
    model.
    """
    kept = set(survey.labels)
    for name, model in models.items():
        if model.counts is None:
            raise SpecError(f"model {name!r} has no answer counts to apply the retention rule")
        enough = {
            label
            for label, count in zip(model.labels, model.counts, strict=True)
            if count >= min_valid
        }
        kept &= enough
    labels = sorted(kept)
    return survey.subset(labels), {name: model.subset(labels) for name, model in models.items()}


def record_cells(
    records: pd.DataFrame,
    respondents: pd.DataFrame,
    question: Question,
    mode: str,
    *,
    cell: str = "cell_id",
    respondent: str = "respondent_id",
    profile: str = "profile_id",
) -> Cells:
    """Cells from elicited records: full answers per respondent, or next-token shares per
    profile.
    """
    chosen = records[
        records["question"].astype(str).eq(question.id)
        & records["mode"].astype(str).eq(mode)
        & records["status"].astype(str).eq("ok")
    ]
    if mode == "fa":
        answers = pd.DataFrame(
            {respondent: chosen["prompt_id"].astype(str), "answer": chosen["answer"]}
        )
        return fa_cells(answers, respondents, question, cell=cell, respondent=respondent)
    shares = pd.DataFrame(list(chosen["shares"]), columns=list(question.labels))
    shares[profile] = chosen["prompt_id"].astype(str).to_numpy()
    return ntp_cells(shares, respondents, question, cell=cell, profile=profile)
