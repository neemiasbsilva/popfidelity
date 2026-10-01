from __future__ import annotations

from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

import pandas as pd

from .cells import Cells
from .elicit.records import read_records
from .errors import SpecError
from .questions import Question

__all__ = ["read_cells", "read_records", "read_table", "write_cells", "write_table"]

TEXT_COLUMNS: tuple[str, ...] = (
    "cell_id",
    "question",
    "option",
    "source",
    "model",
    "mode",
    "run",
    "prompt_id",
    "profile_id",
)


def read_table(path: str | Path) -> pd.DataFrame:
    """A CSV, TSV, Parquet or JSON-lines table, chosen by the file suffix; label columns stay
    text and numbers read back exactly.
    """
    location = Path(path)
    suffix = location.suffix.lower()
    if suffix == ".parquet":
        return pd.read_parquet(location)
    if suffix in {".jsonl", ".ndjson"}:
        return pd.read_json(location, lines=True)
    separator = "\t" if suffix in {".tsv", ".tab"} else ","
    return pd.read_csv(
        location,
        sep=separator,
        float_precision="round_trip",
        dtype=dict.fromkeys(TEXT_COLUMNS, str),
    )


def write_table(frame: pd.DataFrame, path: str | Path) -> None:
    """Writes a table as CSV or Parquet by suffix, creating the folder."""
    location = Path(path)
    location.parent.mkdir(parents=True, exist_ok=True)
    if location.suffix.lower() == ".parquet":
        frame.to_parquet(location, index=False)
    else:
        frame.to_csv(location, index=False)


def read_cells(
    path: str | Path,
    questions: Mapping[str, Question] | None = None,
    **filters: Any,
) -> dict[str, Cells]:
    """Every question of a long cells table, keyed by question, after keeping rows that match
    `filters`.
    """
    frame = read_table(path)
    for column, value in filters.items():
        if column not in frame.columns:
            raise SpecError(f"no {column!r} column to filter on")
        frame = frame[frame[column].astype(str) == str(value)]
    if frame.empty:
        raise SpecError(f"no cells in {path} for {filters}")
    if "question" not in frame.columns:
        raise SpecError(f"{path} has no 'question' column")
    names = list(dict.fromkeys(str(value) for value in frame["question"]))
    return {
        name: Cells.from_long(
            frame,
            question=name,
            options=None if questions is None or name not in questions else questions[name].labels,
        )
        for name in names
    }


def write_cells(cells: Iterable[Cells], path: str | Path, **identity: Any) -> None:
    """Writes cells as one long table with constant identity columns such as `source` or `mode`."""
    write_table(pd.concat([item.to_long(**identity) for item in cells], ignore_index=True), path)
