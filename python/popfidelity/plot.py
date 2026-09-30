from __future__ import annotations

from typing import Any

import pandas as pd

COMPONENTS: dict[str, str] = {
    "score_accuracy": "Accuracy",
    "score_adaptability": "Adaptability",
    "score_structure": "Structure",
    "pfs": "PFS",
}

MARKERS = ("o", "s", "^", "D")


def components(groups: pd.DataFrame, title: str | None = None) -> Any:
    """Dot plot of accuracy, adaptability, structure and PFS for every subgroup of a scored
    table; needs the `plot` extra.
    """
    import matplotlib.pyplot as plt

    rows = groups.reset_index(drop=True)
    labels = [
        "all" if group == "population" else f"{group}: {level}"
        for group, level in zip(rows["group"], rows["level"], strict=True)
    ]
    figure, axes = plt.subplots(figsize=(6.0, 0.3 * len(rows) + 1.2))
    positions = list(range(len(rows)))[::-1]
    for (column, name), marker in zip(COMPONENTS.items(), MARKERS, strict=True):
        axes.scatter(rows[column], positions, label=name, marker=marker, s=24)
    axes.set_yticks(positions, labels)
    axes.set_xlim(-0.02, 1.02)
    axes.set_xlabel("Score")
    axes.grid(axis="x", alpha=0.3)
    axes.legend(loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=4, frameon=False)
    if title:
        axes.set_title(title, pad=24)
    figure.tight_layout()
    return figure
