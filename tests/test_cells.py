from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import popfidelity as pf


def cells(
    labels: tuple[str, ...], shares: list[list[float]], counts: list[float] | None = None
) -> pf.Cells:
    return pf.Cells(
        labels=labels,
        options=("low", "mid", "high"),
        shares=np.asarray(shares),
        counts=None if counts is None else np.asarray(counts),
        question="item",
    )


def test_cells_reject_rows_that_are_not_distributions() -> None:
    with pytest.raises(pf.SpecError, match="sums to"):
        cells(("a",), [[0.5, 0.5, 0.5]])
    with pytest.raises(pf.SpecError, match="repeat"):
        cells(("a", "a"), [[1, 0, 0], [0, 1, 0]])
    with pytest.raises(pf.SpecError, match="finite"):
        cells(("a",), [[np.nan, 0.5, 0.5]])


def test_long_tables_round_trip_with_counts_and_option_order() -> None:
    original = cells(("b", "a"), [[0.2, 0.3, 0.5], [1, 0, 0]], [30, 40])
    frame = original.to_long(source="survey")
    assert list(frame.columns) == ["cell_id", "question", "option", "share", "n", "source"]
    back = pf.Cells.from_long(frame, options=["low", "mid", "high"], question="item")
    assert back.labels == ("a", "b")
    np.testing.assert_allclose(back.shares, [[1.0, 0.0, 0.0], [0.2, 0.3, 0.5]])
    assert back.counts is not None
    np.testing.assert_allclose(back.counts, [40.0, 30.0])


def test_missing_options_count_as_zero_and_unknown_options_fail() -> None:
    frame = pd.DataFrame(
        {
            "cell_id": ["a", "a"],
            "question": "item",
            "option": ["low", "high"],
            "share": [0.25, 0.75],
        }
    )
    found = pf.Cells.from_long(frame, options=["low", "mid", "high"])
    np.testing.assert_allclose(found.shares, [[0.25, 0.0, 0.75]])
    with pytest.raises(pf.SpecError, match="not in the question"):
        pf.Cells.from_long(frame, options=["low", "mid"])


def test_align_keeps_the_sorted_common_cells() -> None:
    first = cells(("c", "a", "b"), [[1, 0, 0], [0, 1, 0], [0, 0, 1]])
    second = cells(("b", "c", "d"), [[1, 0, 0], [0, 1, 0], [0, 0, 1]])
    left, right = pf.align(first, second)
    assert left.labels == right.labels == ("b", "c")
    np.testing.assert_allclose(right.shares, [[1, 0, 0], [0, 1, 0]])
