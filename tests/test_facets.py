from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import popfidelity as pf


def test_the_machine_bias_spec_reads_families_off_cell_labels(repo_root: Path) -> None:
    spec = pf.read_facets(repo_root / "examples" / "machine-bias" / "facets.yaml")
    facets = spec.from_labels(
        [
            "Mexico 1996 NA <25 Low NA Single",
            "Australia 2018 Female 35-44 High Working Married",
        ]
    )
    frame = facets.to_frame().set_index("cell_id")
    assert frame.loc["Mexico 1996 NA <25 Low NA Single", "wave"] == "1995-1997"
    assert bool(pd.isna(frame.loc["Mexico 1996 NA <25 Low NA Single", "sex"]))
    assert frame.loc["Australia 2018 Female 35-44 High Working Married", "wave"] == "2017-2018"
    country = next(family for family in facets.families if family.name == "country")
    assert country.levels == ("Australia", "Mexico")
    assert facets.cells[0].startswith("Australia")
    np.testing.assert_array_equal(country.codes(), [0, 1])


def test_listed_levels_come_first_and_unlisted_ones_follow_sorted() -> None:
    frame = pd.DataFrame({"cell_id": ["a", "b", "c", "d"], "age": ["old", "young", "middle", "NA"]})
    facets = pf.facets_from_frame(frame, orders={"age": ["young", "old"]})
    assert facets.families[0].levels == ("young", "old", "middle")
    assert facets.families[0].assignment[3] is None


def test_respondents_of_one_cell_must_share_a_level() -> None:
    people = pd.DataFrame({"cell_id": ["a", "a", "b"], "sex": ["F", "M", "F"]})
    with pytest.raises(pf.SpecError, match="mixes levels"):
        pf.facets_from_respondents(people, families=["sex"])


def test_subgroup_rows_follow_level_order_and_skip_empty_levels() -> None:
    rng = np.random.default_rng(3)
    labels = tuple(f"cell{index}" for index in range(12))
    survey = pf.Cells(labels, ("x", "y", "z"), rng.dirichlet(np.ones(3), size=12))
    model = pf.Cells(labels, ("x", "y", "z"), rng.dirichlet(np.ones(3), size=12))
    frame = pd.DataFrame({"cell_id": labels, "half": ["late"] * 6 + ["early"] * 6})
    facets = pf.facets_from_frame(frame, orders={"half": ["early", "late", "never"]})
    groups = pf.score_groups(survey, model, facets)
    assert list(zip(groups["group"], groups["level"], strict=True)) == [
        ("population", "all"),
        ("half", "early"),
        ("half", "late"),
    ]
    assert groups["n_cells"].tolist() == [12, 6, 6]
