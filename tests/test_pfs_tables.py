from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.stats import t

import popfidelity as pf


def random_cells(seed: int, count: int = 20, options: int = 4, counts: bool = False) -> pf.Cells:
    rng = np.random.default_rng(seed)
    labels = tuple(f"cell{index:02d}" for index in range(count))
    names = tuple(f"o{index}" for index in range(options))
    weights = rng.integers(20, 90, size=count).astype(float) if counts else None
    return pf.Cells(labels, names, rng.dirichlet(np.ones(options), size=count), weights)


def test_paired_rows_carry_base_values_and_their_differences() -> None:
    survey = random_cells(1, counts=True)
    tuned = random_cells(2)
    base = random_cells(3)
    paired = pf.compare(survey, tuned, base, identity={"question": "q"})
    alone = pf.score(survey, tuned)
    base_alone = pf.score(survey, base)
    row = paired.iloc[0]
    assert row["question"] == "q"
    assert row["pfs"] == pytest.approx(alone["pfs"], abs=1e-15)
    assert row["base_pfs"] == pytest.approx(base_alone["pfs"], abs=1e-15)
    assert row["delta_pfs_vs_base"] == pytest.approx(alone["pfs"] - base_alone["pfs"], abs=1e-15)
    assert row["base_binding_component"] == base_alone["binding_component"]


def test_paired_scoring_uses_only_the_cells_all_three_share() -> None:
    survey = random_cells(4)
    tuned = random_cells(5).subset([f"cell{index:02d}" for index in range(15)])
    base = random_cells(6).subset([f"cell{index:02d}" for index in range(5, 20)])
    paired = pf.compare(survey, tuned, base)
    assert paired.loc[0, "n_cells"] == 10


def test_variants_add_a_variant_column_and_one_row_each() -> None:
    survey = random_cells(7, counts=True)
    model = random_cells(8)
    frame = pf.score_groups(survey, model, variants=pf.VARIANTS)
    assert frame["variant"].tolist() == [variant.name for variant in pf.VARIANTS]
    weighted = frame.set_index("variant").loc["weighted_cells"]
    assert survey.counts is not None
    assert weighted["n_respondents"] == pytest.approx(float(survey.counts.sum()))


def test_weighted_variants_need_survey_counts() -> None:
    with pytest.raises(pf.FidelityError, match="respondent counts"):
        pf.score(random_cells(9), random_cells(10), pf.variant("weighted_cells"))


def test_cross_question_pfs_is_a_geometric_mean_and_components_arithmetic() -> None:
    frame = pd.DataFrame(
        {
            "question": ["a", "b"],
            "model": ["m", "m"],
            "group": ["population", "population"],
            "level": ["all", "all"],
            "n_cells": [10, 8],
            "score_accuracy": [0.8, 0.6],
            "score_adaptability": [0.5, 0.9],
            "score_structure": [0.4, 0.1],
            "pfs": [0.64, 0.25],
            "model_flat": [False, True],
        }
    )
    overall = pf.across_questions(frame, ["model", "group", "level"]).iloc[0]
    assert overall["pfs"] == pytest.approx(np.sqrt(0.64 * 0.25))
    assert overall["score_accuracy"] == pytest.approx(0.7)
    assert overall["n_cells"] == 8
    assert overall["n_questions"] == 2
    assert bool(overall["model_flat"]) is True
    assert overall["binding_component"] == "structure"


def test_a_zero_pfs_on_one_question_zeroes_the_cross_question_score() -> None:
    frame = pd.DataFrame(
        {
            "question": ["a", "b"],
            "group": ["population"] * 2,
            "level": ["all"] * 2,
            "score_accuracy": [0.8, 0.6],
            "score_adaptability": [0.5, 0.9],
            "score_structure": [0.0, 0.1],
            "pfs": [0.0, 0.25],
        }
    )
    assert pf.across_questions(frame, ["group", "level"]).loc[0, "pfs"] == 0.0


def test_replicate_intervals_pool_the_run_to_run_variance() -> None:
    frame = pd.DataFrame(
        {
            "question": ["q"] * 5,
            "model": ["a", "a", "a", "b", "b"],
            "replicate": [1, 2, 3, 1, 2],
            "pfs": [0.30, 0.34, 0.32, 0.50, 0.46],
            "model_flat": [False, False, True, False, False],
        }
    )
    collapsed = pf.across_replicates(
        frame, ["question", "model"], spread=["pfs"], pool_by=["question"]
    )
    first = collapsed.set_index("model").loc["a"]
    second = collapsed.set_index("model").loc["b"]
    assert first["n_replicates"] == 3
    assert bool(first["model_flat"]) is True
    deviations = np.array([np.std([0.30, 0.34, 0.32], ddof=1), np.std([0.50, 0.46], ddof=1)])
    freedom = np.array([2.0, 1.0])
    pooled = np.sqrt((freedom * deviations**2).sum() / freedom.sum())
    quantile = t.ppf(0.975, freedom.sum())
    assert first["pfs_ci"] == pytest.approx(quantile * pooled / np.sqrt(3), rel=1e-12)
    assert second["pfs_ci"] == pytest.approx(quantile * pooled / np.sqrt(2), rel=1e-12)


def test_a_single_run_has_no_interval() -> None:
    frame = pd.DataFrame({"model": ["a"], "replicate": [1], "pfs": [0.3]})
    collapsed = pf.across_replicates(frame, ["model"], spread=["pfs"])
    assert bool(pd.isna(collapsed.loc[0, "pfs_ci"]))


def test_binding_component_skips_undefined_components() -> None:
    frame = pd.DataFrame(
        {
            "score_accuracy": [0.9, np.nan, np.nan],
            "score_adaptability": [0.2, 0.5, np.nan],
            "score_structure": [0.2, np.nan, np.nan],
        }
    )
    assert pf.binding_component(frame).tolist() == ["adaptability", "adaptability", None]


def test_cell_table_labels_quality_bands_right_closed() -> None:
    survey = pf.Cells(("a", "b"), ("yes", "no"), np.array([[0.5, 0.5], [0.5, 0.5]]))
    model = pf.Cells(("a", "b"), ("yes", "no"), np.array([[0.54, 0.46], [0.8, 0.2]]))
    table = pf.score_cells(survey, model, question="q")
    assert table["quality_band"].tolist() == ["very good", "very bad"]
    assert table["question"].tolist() == ["q", "q"]


def test_report_verdict_names_the_direction_of_an_adaptability_failure() -> None:
    from popfidelity.report import verdict

    flat = pd.Series({"binding_component": "adaptability", "adaptability_ratio": 0.4})
    loud = pd.Series({"binding_component": "adaptability", "adaptability_ratio": 1.55})
    assert "flattens" in verdict(flat)
    assert "exaggerates" in verdict(loud)


def test_report_verdict_tells_a_reversed_order_from_wrong_groups() -> None:
    from popfidelity.report import verdict

    base = {"binding_component": "structure", "model_flat": False}
    reversed_order = pd.Series({**base, "rho_structure": 0.9, "rho_orientation": -0.8})
    wrong_groups = pd.Series({**base, "rho_structure": 0.1, "rho_orientation": 0.8})
    flat = pd.Series({**base, "model_flat": True})
    assert "orders the groups differently" in verdict(reversed_order)
    assert "do not differ in the model" in verdict(wrong_groups)
    assert "same answers" in verdict(flat)
    accuracy = pd.Series({"binding_component": "accuracy", "score_accuracy": 0.5})
    assert "far from the survey's" in verdict(accuracy)
    assert "too few cells" in verdict(pd.Series({"binding_component": None}))
    fine = pd.Series({"binding_component": "adaptability", "score_adaptability": 0.96})
    assert verdict(fine).startswith("No failure")


def test_report_adds_a_verdict_to_each_population_row(repo_root: Path) -> None:
    from popfidelity.report import markdown

    groups = pd.read_csv(repo_root / "examples" / "twin2k" / "results" / "groups.csv")
    text = markdown(groups[groups["question"].eq("carbon_tax")])
    assert "gpt-4.1-mini-demographics: Adaptability binds" in text
    assert "flattens the differences" in text
