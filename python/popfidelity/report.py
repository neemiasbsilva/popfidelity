from __future__ import annotations

from collections.abc import Sequence

import pandas as pd

COMPONENTS = ("score_accuracy", "score_adaptability", "score_structure", "pfs", "score_center")


def _table(frame: pd.DataFrame, columns: Sequence[str]) -> str:
    header = "| " + " | ".join(columns) + " |"
    rule = "| " + " | ".join("---" for _ in columns) + " |"
    lines = [header, rule]
    for row in frame[list(columns)].itertuples(index=False):
        cells = [f"{value:.3f}" if isinstance(value, float) else str(value) for value in row]
        lines.append("| " + " | ".join(cells) + " |")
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
    subgroups = groups[~groups["group"].eq("population")]
    if not subgroups.empty:
        lowest = subgroups.sort_values("pfs").head(worst)
        parts += ["", f"## The {worst} subgroups with the lowest PFS", ""]
        parts.append(_table(lowest, [*identity, "group", "level", "n_cells", *COMPONENTS]))
    parts += [
        "",
        "PFS is the geometric mean of accuracy, adaptability and structure "
        "(da Silva et al., 2026); centre alignment is reported beside it, not inside it.",
        "",
    ]
    return "\n".join(parts)
