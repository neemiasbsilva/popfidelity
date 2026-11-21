from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd

from . import _core, _threads
from .cells import Cells, align
from .facets import Facets
from .variants import DEFAULT, Variant

POPULATION = "population"

EVERY_CELL = "all"

COMPONENTS: dict[str, str] = {
    "score_accuracy": "accuracy",
    "score_adaptability": "adaptability",
    "score_structure": "structure",
}

SCORE_COLUMNS: tuple[str, ...] = (
    "score_accuracy",
    "score_adaptability",
    "score_structure",
    "score_center",
    "pfs",
    "pfs_with_center",
)

GROUP_COLUMNS: tuple[str, ...] = (
    "n_cells",
    "n_pairs",
    "n_respondents",
    "e_mean_nemd",
    "e_q10_nemd",
    "e_q25_nemd",
    "e_median_nemd",
    "e_q75_nemd",
    "e_q90_nemd",
    "d_survey",
    "d_model",
    "adaptability_ratio",
    "rho_structure",
    "rho_structure_p_value",
    "rho_orientation",
    "model_flat",
    "c_center_nemd",
    *SCORE_COLUMNS,
    "binding_component",
)

PAIRED_METRICS: tuple[str, ...] = (
    "e_mean_nemd",
    "d_model",
    "adaptability_ratio",
    "rho_structure",
    "rho_orientation",
    "c_center_nemd",
    *SCORE_COLUMNS,
)

GEOMETRIC_ACROSS_QUESTIONS: tuple[str, ...] = ("pfs", "pfs_with_center")

BASE = "base_"


def delta_column(metric: str) -> str:
    """Name of the tuned-minus-base change of a metric."""
    return f"delta_{metric}_vs_base"


def _families(facets: Facets | None, labels: Sequence[str]) -> list[Any]:
    if facets is None:
        return []
    return facets.for_cells(labels).specs()


def _variants(variant: Variant, variants: Sequence[Variant] | None) -> list[Variant]:
    return [variant] if variants is None else list(variants)


def _frame(
    rows: list[dict[str, Any]],
    identity: Mapping[str, Any] | None,
    keep_variant: bool,
    columns: Sequence[str],
) -> pd.DataFrame:
    frame = pd.DataFrame(rows)
    lead = ["group", "level", *(["variant"] if keep_variant else [])]
    frame = frame[[*lead, *columns]]
    for position, (name, value) in enumerate((identity or {}).items()):
        frame.insert(position, name, value)
    return frame


def score_groups(
    survey: Cells,
    model: Cells,
    facets: Facets | None = None,
    *,
    variant: Variant = DEFAULT,
    variants: Sequence[Variant] | None = None,
    identity: Mapping[str, Any] | None = None,
    threads: int | None = None,
) -> pd.DataFrame:
    """Population Fidelity of the pooled population and of every facet level, one row per
    subgroup.
    """
    survey, model = align(survey, model)
    chosen = _variants(variant, variants)
    rows = _core.score_groups(
        survey.shares,
        model.shares,
        survey.counts,
        _families(facets, survey.labels),
        [item.spec() for item in chosen],
        _threads.resolve(threads),
    )
    return _frame(rows, identity, variants is not None, GROUP_COLUMNS)


def score(
    survey: Cells,
    model: Cells,
    variant: Variant = DEFAULT,
    *,
    threads: int | None = None,
) -> dict[str, Any]:
    """Population Fidelity Score, its components and diagnostics on the cells both sides share."""
    frame = score_groups(survey, model, variant=variant, threads=threads)
    return {
        str(key): (value.item() if isinstance(value, np.generic) else value)
        for key, value in frame.iloc[0].drop(["group", "level"]).items()
    }


def score_cells(survey: Cells, model: Cells, **identity: Any) -> pd.DataFrame:
    """Each cell's normalised EMD, accuracy and Boelaert et al. quality band."""
    survey, model = align(survey, model)
    errors = _core.cell_errors(survey.shares, model.shares)
    frame = pd.DataFrame(
        {
            "cell_id": list(survey.labels),
            "nemd": errors,
            "score_accuracy": np.clip(1.0 - errors, 0.0, 1.0),
            "quality_band": _core.quality_bands(errors),
        }
    )
    for position, (name, value) in enumerate(identity.items()):
        frame.insert(position, name, value)
    return frame


def compare(
    survey: Cells,
    tuned: Cells,
    base: Cells,
    facets: Facets | None = None,
    *,
    variant: Variant = DEFAULT,
    variants: Sequence[Variant] | None = None,
    identity: Mapping[str, Any] | None = None,
    threads: int | None = None,
) -> pd.DataFrame:
    """A tuned and a base condition scored on the cells all three share, with base values and
    changes.
    """
    survey, tuned, base = align(survey, tuned, base)
    chosen = _variants(variant, variants)
    rows = _core.compare(
        survey.shares,
        tuned.shares,
        base.shares,
        survey.counts,
        _families(facets, survey.labels),
        [item.spec() for item in chosen],
        _threads.resolve(threads),
    )
    paired = [
        *GROUP_COLUMNS,
        *(f"{BASE}{metric}" for metric in PAIRED_METRICS),
        f"{BASE}model_flat",
        f"{BASE}binding_component",
    ]
    frame = _frame(rows, identity, variants is not None, paired)
    for metric in PAIRED_METRICS:
        frame[delta_column(metric)] = frame[metric] - frame[f"{BASE}{metric}"]
    return frame


def binding_component(frame: pd.DataFrame, prefix: str = "") -> pd.Series:
    """The smallest of accuracy, adaptability and structure in each row, skipping undefined ones."""
    columns = [f"{prefix}{column}" for column in COMPONENTS]
    values = frame[columns].to_numpy(dtype=np.float64)
    names = list(COMPONENTS.values())
    found: list[str | None] = []
    for row in values:
        defined = ~np.isnan(row)
        found.append(names[int(np.nanargmin(row))] if defined.any() else None)
    return pd.Series(found, index=frame.index, dtype=object)


def _geometric(values: pd.Series) -> float:
    array = pd.to_numeric(values, errors="coerce").to_numpy(dtype=np.float64)
    if not array.size or bool(np.isnan(array).any()):
        return float("nan")
    if bool((array <= 0).any()):
        return 0.0
    return float(np.exp(np.log(array).mean()))


def across_questions(frame: pd.DataFrame, keys: Sequence[str]) -> pd.DataFrame:
    """Scores averaged over questions: geometric means for PFS, arithmetic means for everything
    else.
    """
    numeric = [
        column
        for column in frame.columns
        if column not in (*keys, "question")
        and pd.api.types.is_numeric_dtype(frame[column])
        and not pd.api.types.is_bool_dtype(frame[column])
    ]
    flags = [
        column
        for column in frame.columns
        if column not in keys and pd.api.types.is_bool_dtype(frame[column])
    ]
    aggregates: dict[str, tuple[str, Any]] = {"n_questions": ("question", "nunique")}
    for column in numeric:
        if column == "n_cells":
            aggregates[column] = (column, "min")
        elif column.removeprefix(BASE) in GEOMETRIC_ACROSS_QUESTIONS:
            aggregates[column] = (column, _geometric)
        else:
            aggregates[column] = (column, "mean")
    aggregates.update({flag: (flag, "any") for flag in flags})
    overall = frame.groupby(list(keys), dropna=False, sort=False).agg(**aggregates).reset_index()
    if all(column in overall.columns for column in COMPONENTS):
        overall["binding_component"] = binding_component(overall)
    base_columns = [f"{BASE}{column}" for column in COMPONENTS]
    if all(column in overall.columns for column in base_columns):
        overall[f"{BASE}binding_component"] = binding_component(overall, BASE)
        for metric in PAIRED_METRICS:
            if metric in overall.columns and f"{BASE}{metric}" in overall.columns:
                overall[delta_column(metric)] = overall[metric] - overall[f"{BASE}{metric}"]
    return overall


def across_replicates(
    frame: pd.DataFrame,
    keys: Sequence[str],
    *,
    spread: Sequence[str] = (),
    pool_by: Sequence[str] | None = None,
    replicate: str = "replicate",
    confidence: float = 0.95,
) -> pd.DataFrame:
    """Replicate runs averaged per condition, with run-to-run SDs and pooled t-interval half-
    widths.
    """
    present = [key for key in keys if key in frame.columns]
    rest = [column for column in frame.columns if column not in (*present, replicate)]
    flags = [column for column in rest if pd.api.types.is_bool_dtype(frame[column])]
    numeric = [
        column
        for column in rest
        if column not in flags and pd.api.types.is_numeric_dtype(frame[column])
    ]
    labels = [column for column in rest if column not in flags and column not in numeric]
    aggregates: dict[str, tuple[str, Any]] = {
        **{column: (column, "mean") for column in numeric},
        **{column: (column, "any") for column in flags},
        **{column: (column, "first") for column in labels},
        "n_replicates": (replicate, "nunique"),
    }
    grouped = frame.groupby(present, dropna=False, sort=False)
    collapsed = grouped.agg(**aggregates)
    measured = [column for column in spread if column in numeric]
    if measured:
        deviations = grouped[measured].std(ddof=1).add_suffix("_sd")
        collapsed = pd.concat([collapsed, deviations], axis=1)
    collapsed = collapsed.reset_index()
    for column in measured:
        collapsed[f"{column}_ci"] = _interval(collapsed, column, pool_by, confidence)
    ordered = [
        *present,
        *rest,
        "n_replicates",
        *(f"{column}_sd" for column in measured),
        *(f"{column}_ci" for column in measured),
    ]
    return collapsed[ordered]


def _interval(
    collapsed: pd.DataFrame,
    column: str,
    pool_by: Sequence[str] | None,
    confidence: float,
) -> pd.Series:
    runs = collapsed["n_replicates"].astype(float)
    deviations = collapsed[f"{column}_sd"].astype(float)
    result = pd.Series(np.nan, index=collapsed.index)
    if pool_by is None:
        blocks = [np.array([position]) for position in range(len(collapsed))]
    elif not pool_by:
        blocks = [np.arange(len(collapsed))]
    else:
        indices = collapsed.groupby(list(pool_by), dropna=False, sort=False).indices
        blocks = [np.asarray(positions) for positions in indices.values()]
    for positions in blocks:
        rows = collapsed.index[positions]
        result.loc[rows] = _core.pooled_t_interval(
            deviations.loc[rows].to_numpy(dtype=np.float64),
            runs.loc[rows].to_numpy(dtype=np.float64),
            confidence,
        )
    return result
