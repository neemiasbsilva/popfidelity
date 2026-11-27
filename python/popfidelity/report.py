from __future__ import annotations

from collections.abc import Sequence

import pandas as pd

NO_FAILURE_FROM = 0.9

COMPONENTS = ("score_accuracy", "score_adaptability", "score_structure", "pfs", "score_center")


def _table(frame: pd.DataFrame, columns: Sequence[str]) -> str:
    header = "| " + " | ".join(columns) + " |"
    rule = "| " + " | ".join("---" for _ in columns) + " |"
    lines = [header, rule]
    for row in frame[list(columns)].itertuples(index=False):
        cells = [f"{value:.3f}" if isinstance(value, float) else str(value) for value in row]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def verdict(row: pd.Series) -> str:
    """One sentence on what limits a row, from its limiting component and the numbers behind it."""
    binding = row.get("binding_component")
    if not isinstance(binding, str):
        return "No component is defined: too few cells."
    weakest = row.get(f"score_{binding}")
    if isinstance(weakest, float) and weakest >= NO_FAILURE_FROM:
        return f"No failure: the weakest component, {binding}, is {weakest:.2f}."
    if binding == "accuracy":
        return (
            f"Accuracy binds ({row['score_accuracy']:.2f}): the model's answers are far from "
            "the survey's within each group."
        )
    if binding == "adaptability":
        ratio = row["adaptability_ratio"]
        if pd.isna(ratio):
            return "Adaptability binds: the model's groups differ by the wrong amount."
        if ratio < 1:
            return (
                f"Adaptability binds (A = {ratio:.2f}): the model flattens the differences "
                "between groups."
            )
        return (
            f"Adaptability binds (A = {ratio:.2f}): the model exaggerates the differences "
            "between groups."
        )
    if row.get("model_flat") in (True,):
        return "Structure binds: the model gives every group the same answers."
    spread, order = row["rho_structure"], row["rho_orientation"]
    if pd.isna(spread) or pd.isna(order):
        return "Structure binds: the model differs across the wrong groups."
    if order < spread:
        return (
            f"Structure binds (orientation {order:.2f}): the model orders the groups "
            "differently from the survey."
        )
    return (
        f"Structure binds (rho {spread:.2f}): the groups that differ in the survey do not "
        "differ in the model."
    )


def _verdicts(frame: pd.DataFrame, identity: Sequence[str], extra: Sequence[str] = ()) -> str:
    lines = []
    for _, row in frame.iterrows():
        label = ", ".join(str(row[column]) for column in [*identity, *extra]) or "population"
        lines.append(f"- {label}: {verdict(row)}")
    return "\n".join(lines)


def markdown(groups: pd.DataFrame, *, title: str = "Population fidelity", worst: int = 5) -> str:
    """A short Markdown report: the population rows, then the subgroups with the lowest PFS."""
    identity = [
        column
        for column in ("question", "source", "model", "mode", "variant")
        if column in groups.columns
    ]
    population = groups[groups["group"].eq("population")]
    parts = [f"# {title}", "", "## Population", ""]
    parts.append(_table(population, [*identity, *COMPONENTS, "binding_component"]))
    parts += ["", _verdicts(population, identity)]
    subgroups = groups[~groups["group"].eq("population")]
    if not subgroups.empty:
        lowest = subgroups.sort_values("pfs").head(worst)
        parts += ["", f"## The {worst} subgroups with the lowest PFS", ""]
        parts.append(_table(lowest, [*identity, "group", "level", "n_cells", *COMPONENTS]))
        parts += ["", _verdicts(lowest, identity, ("group", "level"))]
    parts += [
        "",
        "PFS is the geometric mean of accuracy, adaptability and structure "
        "(Anonymous, 2026); centre alignment is reported beside it, not inside it.",
        "",
    ]
    return "\n".join(parts)
