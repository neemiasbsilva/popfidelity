from __future__ import annotations

import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from ._types import IntArray
from .errors import SpecError

SCHEMA_VERSION = 1

MISSING = frozenset({"", "NA", "nan", "NaN", "None", "<NA>"})


@dataclass(frozen=True, slots=True)
class FacetFamily:
    """One demographic family: level names in reporting order and the level of each cell (None when
    missing).
    """

    name: str
    levels: tuple[str, ...]
    assignment: tuple[str | None, ...]

    def codes(self) -> IntArray:
        """Each cell's level index, -1 when missing."""
        index = {level: position for position, level in enumerate(self.levels)}
        return np.asarray(
            [-1 if value is None else index[value] for value in self.assignment], dtype=np.int64
        )


@dataclass(frozen=True, slots=True)
class Facets:
    """Which level of every demographic family each cell belongs to."""

    cells: tuple[str, ...]
    families: tuple[FacetFamily, ...]

    def for_cells(self, labels: Sequence[str]) -> Facets:
        """The facets of the given cells, in their order; unknown cells raise."""
        position = {label: index for index, label in enumerate(self.cells)}
        missing = [label for label in labels if label not in position]
        if missing:
            raise SpecError(f"no facets for cells: {missing[:5]}")
        rows = [position[label] for label in labels]
        return Facets(
            cells=tuple(labels),
            families=tuple(
                FacetFamily(
                    family.name,
                    family.levels,
                    tuple(family.assignment[row] for row in rows),
                )
                for family in self.families
            ),
        )

    def specs(self) -> list[tuple[str, list[str], IntArray]]:
        """The families as the compiled core reads them."""
        return [(family.name, list(family.levels), family.codes()) for family in self.families]

    def to_frame(self) -> pd.DataFrame:
        """One row per cell, one column per family."""
        frame = pd.DataFrame(
            {family.name: list(family.assignment) for family in self.families},
            index=pd.Index(self.cells, name="cell_id"),
        )
        return frame.reset_index()


def _clean(value: Any, missing: frozenset[str]) -> str | None:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return None
    text = str(value)
    return None if text in missing else text


def _ordered(values: Iterable[str | None], order: Sequence[str] | None) -> tuple[str, ...]:
    present = sorted({value for value in values if value is not None})
    if order is None:
        return tuple(present)
    listed = [level for level in order if level in present]
    extra = [level for level in present if level not in set(order)]
    return (*listed, *extra)


def facets_from_frame(
    frame: pd.DataFrame,
    *,
    cell: str = "cell_id",
    families: Sequence[str] | None = None,
    orders: Mapping[str, Sequence[str]] | None = None,
    missing: Iterable[str] = MISSING,
) -> Facets:
    """Facets from a table with one row per cell and one column per family."""
    if cell not in frame.columns:
        raise SpecError(f"no {cell!r} column to identify cells")
    if frame[cell].duplicated().any():
        raise SpecError(f"cells repeat in the {cell!r} column")
    names = (
        [column for column in frame.columns if column != cell]
        if families is None
        else list(families)
    )
    absent = [name for name in names if name not in frame.columns]
    if absent:
        raise SpecError(f"facet columns missing: {absent}")
    tokens = frozenset(missing)
    labels = tuple(str(value) for value in frame[cell])
    built = []
    for name in names:
        assignment = tuple(_clean(value, tokens) for value in frame[name])
        built.append(FacetFamily(name, _ordered(assignment, (orders or {}).get(name)), assignment))
    return Facets(cells=labels, families=tuple(built))


def facets_from_respondents(
    respondents: pd.DataFrame,
    *,
    cell: str = "cell_id",
    families: Sequence[str],
    orders: Mapping[str, Sequence[str]] | None = None,
    missing: Iterable[str] = MISSING,
) -> Facets:
    """Facets read off respondent rows; every respondent of a cell must share each family's
    level.
    """
    tokens = frozenset(missing)
    rows: dict[str, dict[str, str | None]] = {}
    for record in respondents[[cell, *families]].itertuples(index=False):
        label = str(record[0])
        values = {
            name: _clean(value, tokens) for name, value in zip(families, record[1:], strict=True)
        }
        known = rows.setdefault(label, values)
        if known != values:
            raise SpecError(
                f"cell {label!r} mixes levels {known} and {values}; derive facets from cell labels"
            )
    frame = pd.DataFrame([{cell: label, **values} for label, values in sorted(rows.items())])
    return facets_from_frame(frame, cell=cell, families=families, orders=orders, missing=tokens)


@dataclass(frozen=True, slots=True)
class FacetSpec:
    """A facets YAML spec: family order, level orders and how to read families off cell labels."""

    families: tuple[str, ...]
    orders: Mapping[str, tuple[str, ...]] = field(default_factory=dict)
    pattern: str | None = None
    derive: Mapping[str, Mapping[str, Any]] = field(default_factory=dict)
    missing: frozenset[str] = MISSING

    def from_labels(self, labels: Iterable[str]) -> Facets:
        """Facets parsed from cell labels with the spec's pattern and derived families."""
        if self.pattern is None:
            raise SpecError("this facets spec has no label pattern")
        matcher = re.compile(self.pattern)
        rows = []
        for label in sorted(set(labels)):
            found = matcher.fullmatch(label)
            if found is None:
                raise SpecError(f"cell label {label!r} does not match the facets pattern")
            values: dict[str, Any] = dict(found.groupdict())
            for name, rule in self.derive.items():
                source = values.get(str(rule.get("from")))
                mapping = {str(key): value for key, value in (rule.get("map") or {}).items()}
                values[name] = mapping.get(str(source), source) if source is not None else None
            rows.append({"cell_id": label, **{name: values.get(name) for name in self.families}})
        return facets_from_frame(
            pd.DataFrame(rows),
            families=self.families,
            orders=self.orders,
            missing=self.missing,
        )

    def from_frame(self, frame: pd.DataFrame, *, cell: str = "cell_id") -> Facets:
        """Facets from a per-cell table, with the spec's families and level orders."""
        return facets_from_frame(
            frame, cell=cell, families=self.families, orders=self.orders, missing=self.missing
        )


def facet_spec_from_mapping(raw: Mapping[str, Any]) -> FacetSpec:
    """Builds a facets spec from its parsed YAML."""
    version = raw.get("schema_version", SCHEMA_VERSION)
    if version != SCHEMA_VERSION:
        raise SpecError(f"facets spec version {version} is not {SCHEMA_VERSION}")
    entries = raw.get("families")
    if not isinstance(entries, Sequence) or not entries:
        raise SpecError("a facets spec needs a non-empty 'families' list")
    names: list[str] = []
    orders: dict[str, tuple[str, ...]] = {}
    for entry in entries:
        if isinstance(entry, str):
            names.append(entry)
            continue
        name = str(entry["name"])
        names.append(name)
        if entry.get("levels") is not None:
            orders[name] = tuple(str(level) for level in entry["levels"])
    labels = raw.get("labels") or {}
    missing = raw.get("missing")
    return FacetSpec(
        families=tuple(names),
        orders=orders,
        pattern=labels.get("pattern"),
        derive={str(key): dict(value) for key, value in (labels.get("derive") or {}).items()},
        missing=MISSING if missing is None else frozenset(str(token) for token in missing),
    )


def read_facets(path: str | Path) -> FacetSpec:
    """Reads a facets YAML spec."""
    with Path(path).open(encoding="utf-8") as handle:
        raw = yaml.safe_load(handle)
    if not isinstance(raw, Mapping):
        raise SpecError(f"{path} is not a facets spec")
    return facet_spec_from_mapping(raw)
