from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from ._types import FloatArray
from .errors import SpecError

SUM_TOLERANCE = 1e-6

LONG_COLUMNS = ("cell_id", "question", "option", "share", "n")


@dataclass(frozen=True, slots=True, eq=False)
class Cells:
    """Response distributions of one question: one row per cell (subpopulation), one column per
    option.
    """

    labels: tuple[str, ...]
    options: tuple[str, ...]
    shares: FloatArray
    counts: FloatArray | None = None
    question: str = ""

    def __post_init__(self) -> None:
        shares = np.ascontiguousarray(self.shares, dtype=np.float64)
        object.__setattr__(self, "shares", shares)
        if shares.ndim != 2 or shares.shape != (len(self.labels), len(self.options)):
            raise SpecError(
                f"shares of shape {shares.shape} for {len(self.labels)} cells "
                f"and {len(self.options)} options"
            )
        if len(set(self.labels)) != len(self.labels):
            raise SpecError("cell labels repeat")
        if len(self.options) < 2:
            raise SpecError("a question needs at least two options")
        if not np.isfinite(shares).all():
            raise SpecError("shares must be finite; drop cells without answers first")
        sums = shares.sum(axis=1)
        if shares.size and np.abs(sums - 1.0).max() > SUM_TOLERANCE:
            worst = int(np.abs(sums - 1.0).argmax())
            raise SpecError(f"cell {self.labels[worst]!r} sums to {sums[worst]}, not 1")
        if self.counts is not None:
            counts = np.asarray(self.counts, dtype=np.float64)
            if counts.shape != (len(self.labels),):
                raise SpecError("one count per cell")
            object.__setattr__(self, "counts", counts)

    def __len__(self) -> int:
        return len(self.labels)

    def subset(self, labels: Sequence[str]) -> Cells:
        """These cells restricted to the given labels, in that order."""
        position = {label: index for index, label in enumerate(self.labels)}
        missing = [label for label in labels if label not in position]
        if missing:
            raise SpecError(f"cells not present: {missing[:5]}")
        rows = [position[label] for label in labels]
        return Cells(
            labels=tuple(labels),
            options=self.options,
            shares=self.shares[rows],
            counts=None if self.counts is None else self.counts[rows],
            question=self.question,
        )

    def to_long(self, **identity: Any) -> pd.DataFrame:
        """The canonical long table: `cell_id, question, option, share, n` plus constant identity
        columns.
        """
        cells = np.repeat(np.asarray(self.labels, dtype=object), len(self.options))
        options = np.tile(np.asarray(self.options, dtype=object), len(self.labels))
        counts = (
            np.full(cells.shape, np.nan)
            if self.counts is None
            else np.repeat(self.counts, len(self.options))
        )
        frame = pd.DataFrame(
            {
                "cell_id": cells,
                "question": self.question,
                "option": options,
                "share": self.shares.reshape(-1),
                "n": counts,
            }
        )
        for name, value in identity.items():
            frame[name] = value
        return frame

    @classmethod
    def from_long(
        cls,
        frame: pd.DataFrame,
        *,
        options: Sequence[str] | None = None,
        question: str | None = None,
        cell: str = "cell_id",
        option: str = "option",
        share: str = "share",
        count: str | None = "n",
    ) -> Cells:
        """Cells from a long table, one row per cell and option, keeping the given option order."""
        block = frame
        if question is not None and "question" in frame.columns:
            block = frame[frame["question"].astype(str) == question]
        if block.empty:
            raise SpecError(f"no rows for question {question!r}")
        found = list(dict.fromkeys(str(value) for value in block[option]))
        order = list(options) if options is not None else found
        unknown = sorted(set(found) - set(order))
        if unknown:
            raise SpecError(f"options not in the question: {unknown}")
        keyed = block.assign(**{cell: block[cell].astype(str), option: block[option].astype(str)})
        if keyed.duplicated([cell, option]).any():
            raise SpecError("a cell lists the same option twice")
        wide = keyed.pivot(index=cell, columns=option, values=share)
        wide = wide.reindex(columns=order).fillna(0.0).sort_index()
        counts = None
        if count is not None and count in keyed.columns:
            per_cell = keyed.groupby(cell)[count].first().reindex(wide.index)
            counts = None if per_cell.isna().all() else per_cell.to_numpy(dtype=np.float64)
        return cls(
            labels=tuple(str(label) for label in wide.index),
            options=tuple(order),
            shares=wide.to_numpy(dtype=np.float64),
            counts=counts,
            question=question or (str(block["question"].iloc[0]) if "question" in block else ""),
        )

    @classmethod
    def from_wide(
        cls,
        frame: pd.DataFrame,
        options: Sequence[str],
        *,
        cell: str = "cell_id",
        count: str | None = None,
        question: str = "",
        normalise: bool = False,
    ) -> Cells:
        """Cells from a table with one column per option."""
        ordered = frame.assign(**{cell: frame[cell].astype(str)}).sort_values(cell)
        shares = ordered[list(options)].to_numpy(dtype=np.float64)
        if normalise:
            totals = shares.sum(axis=1, keepdims=True)
            shares = np.divide(shares, totals, out=np.full_like(shares, np.nan), where=totals > 0)
        return cls(
            labels=tuple(ordered[cell]),
            options=tuple(options),
            shares=shares,
            counts=None if count is None else ordered[count].to_numpy(dtype=np.float64),
            question=question,
        )


def common_labels(*groups: Cells) -> list[str]:
    """Labels present in every group of cells, sorted."""
    if not groups:
        return []
    shared = set(groups[0].labels)
    for group in groups[1:]:
        shared &= set(group.labels)
    return sorted(shared)


def align(*groups: Cells) -> tuple[Cells, ...]:
    """The groups restricted to their common cells, in sorted order; options must agree."""
    if not groups:
        return ()
    options = groups[0].options
    for group in groups[1:]:
        if group.options != options:
            raise SpecError(f"options differ: {list(options)} and {list(group.options)}")
    labels = common_labels(*groups)
    if not labels:
        raise SpecError("the groups share no cells")
    return tuple(group.subset(labels) for group in groups)


def cells_by_question(
    frame: pd.DataFrame,
    *,
    questions: Iterable[str] | None = None,
    options: dict[str, Sequence[str]] | None = None,
) -> dict[str, Cells]:
    """Every question of a long table as cells, keyed by question id."""
    if "question" not in frame.columns:
        raise SpecError("a long table needs a 'question' column")
    names = (
        list(dict.fromkeys(str(value) for value in frame["question"]))
        if questions is None
        else list(questions)
    )
    return {
        name: Cells.from_long(frame, question=name, options=(options or {}).get(name))
        for name in names
    }
