from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy.stats import chi2_contingency, spearmanr

import popfidelity as pf
from popfidelity import baselines, dispersion, structure, uncertainty
from popfidelity.examples import synthetic


def test_shrinking_toward_the_centre_gives_closed_form_scores() -> None:
    examples = synthetic(cells=40, options=5, shrink=0.4, seed=11)
    survey, model = examples["survey"], examples["shrink"]
    found = pf.score(survey, model)
    centre = survey.shares.mean(axis=0)
    error = pf.metrics.distance(survey, centre).mean() * 0.6
    assert found["adaptability_ratio"] == pytest.approx(0.4, abs=1e-12)
    assert found["rho_structure"] == pytest.approx(1.0, abs=1e-12)
    assert found["score_center"] == pytest.approx(1.0, abs=1e-12)
    assert found["score_accuracy"] == pytest.approx(1 - error, abs=1e-12)
    assert found["pfs"] == pytest.approx(((1 - error) * 0.4) ** (1 / 3), abs=1e-12)


def test_collapse_and_swap_fail_the_way_the_framework_predicts() -> None:
    examples = synthetic(cells=30, seed=12)
    collapsed = pf.score(examples["survey"], examples["collapse"])
    assert (
        collapsed["model_flat"]
        and collapsed["pfs"] == 0.0
        and collapsed["score_center"] == pytest.approx(1.0)
    )
    swapped = pf.score(examples["survey"], examples["swap"])
    assert swapped["adaptability_ratio"] == pytest.approx(1.0, abs=1e-12)
    assert swapped["score_center"] == pytest.approx(1.0, abs=1e-12)
    assert swapped["rho_structure"] < 0.5


def test_survey_centre_null_matches_the_centre_but_scores_zero() -> None:
    survey = synthetic(cells=25, seed=13)["survey"]
    nulls = baselines.null_scores(survey).set_index("baseline")
    assert nulls.loc["survey_center", "score_center"] == pytest.approx(1.0)
    assert nulls.loc["survey_center", "pfs"] == 0.0
    assert bool(nulls.loc["survey_center", "model_flat"])
    assert baselines.above_null(0.9, 0.8) == pytest.approx(0.5)
    assert np.isnan(baselines.above_null(0.9, 1.0))


def test_leave_one_out_predicts_each_cell_from_the_others() -> None:
    survey = synthetic(cells=6, seed=14)["survey"]
    prediction = baselines.leave_one_out(survey)
    expected = (survey.shares.sum(axis=0) - survey.shares[2]) / 5
    np.testing.assert_allclose(prediction.shares[2], expected)


def test_sd_ratio_pooled_and_within_cells() -> None:
    survey = pf.Cells(("a", "b"), ("1", "2", "3"), np.array([[0.5, 0.0, 0.5], [0.5, 0.0, 0.5]]))
    model = pf.Cells(("a", "b"), ("1", "2", "3"), np.array([[0.25, 0.5, 0.25], [0.25, 0.5, 0.25]]))
    assert dispersion.sd_ratio(survey, model) == pytest.approx(np.sqrt(0.5))
    assert dispersion.sd_ratio(survey, model, within=True) == pytest.approx(np.sqrt(0.5))


def test_gap_inflation_compares_level_gaps() -> None:
    labels = ("a", "b", "c", "d")
    survey = pf.Cells(
        labels, ("no", "yes"), np.array([[0.6, 0.4], [0.6, 0.4], [0.4, 0.6], [0.4, 0.6]])
    )
    model = pf.Cells(
        labels, ("no", "yes"), np.array([[0.9, 0.1], [0.9, 0.1], [0.1, 0.9], [0.1, 0.9]])
    )
    facets = pf.facets_from_frame(pd.DataFrame({"cell_id": labels, "party": ["x", "x", "y", "y"]}))
    found = dispersion.gap_inflation(survey, model, facets, "party", from_option=1)
    assert found["survey_gap"] == pytest.approx(0.2)
    assert found["gap_inflation"] == pytest.approx(4.0)


def test_association_matches_scipy_and_stereotyping_compares_sides() -> None:
    counts = np.array([50.0, 30.0, 20.0])
    shares = np.array([[0.5, 0.3, 0.2], [0.2, 0.3, 0.5], [0.25, 0.5, 0.25]])
    cells = pf.Cells(("a", "b", "c"), ("x", "y", "z"), shares, counts)
    found = dispersion.association(cells)
    statistic, p_value, _, _ = chi2_contingency(shares * counts[:, None], correction=False)
    assert found["chi_square"] == pytest.approx(statistic)
    assert found["p_value"] == pytest.approx(p_value, rel=1e-9)
    shifted = pf.Cells(cells.labels, cells.options, shares[[0, 0, 0]], counts)
    result = dispersion.stereotyping(cells, shifted)
    assert result["eta_squared_model"] == pytest.approx(0.0, abs=1e-12)
    assert result["delta_eta_squared"] < 0


def test_support_and_modal_collapse() -> None:
    survey = pf.Cells(("a",), ("x", "y", "z"), np.array([[0.2, 0.3, 0.5]]))
    model = pf.Cells(("a",), ("x", "y", "z"), np.array([[0.0, 0.0, 1.0]]))
    support = dispersion.support_collapse(survey, model)
    assert support.loc[0, "collapsed_options"] == 2
    assert support.loc[0, "unexpressed_prevalence"] == pytest.approx(0.5)
    assert bool(dispersion.modal_collapse(survey, model).loc[0, "collapsed"])


def test_the_mantel_statistic_is_the_pfs_structure_and_its_p_value_is_seeded() -> None:
    examples = synthetic(cells=20, seed=15)
    survey, model = examples["survey"], examples["shrink"]
    test = structure.structure_test(survey, model, permutations=199, seed=3, threads=1)
    assert test["statistic"] == pytest.approx(pf.score(survey, model)["rho_structure"], abs=1e-12)
    assert test["p_value"] == pytest.approx(1 / 200)
    again = structure.structure_test(survey, model, permutations=199, seed=3, threads=4)
    assert again == test


def test_mantel_on_unrelated_matrices_is_not_significant() -> None:
    rng = np.random.default_rng(16)
    first = pf.metrics.pairwise(rng.dirichlet(np.ones(4), size=15))
    second = pf.metrics.pairwise(rng.dirichlet(np.ones(4), size=15))
    test = structure.mantel(first, second, permutations=499, seed=1)
    assert 0.05 < test["p_value"] <= 1.0
    assert structure.correlation(first, second)[0] == pytest.approx(
        spearmanr(first, second).statistic
    )


def test_bootstrap_and_permutation_null_are_reproducible_across_thread_counts() -> None:
    examples = synthetic(cells=25, seed=17)
    survey, model = examples["survey"], examples["shrink"]
    one = uncertainty.bootstrap(survey, model, draws=60, seed=5, threads=1)
    many = uncertainty.bootstrap(survey, model, draws=60, seed=5, threads=4)
    pd.testing.assert_frame_equal(one, many)
    row = one.set_index("metric").loc["pfs"]
    assert row["ci_low"] <= row["estimate"] <= row["ci_high"]
    null = uncertainty.permutation_null(survey, model, draws=99, seed=5).set_index("metric")
    assert null.loc["rho_structure", "p_value"] == pytest.approx(1 / 100)


def test_quality_table_percentages_sum_to_100() -> None:
    examples = synthetic(cells=30, seed=18)
    table = structure.quality_table(examples["survey"], examples["swap"])
    assert table["percent"].sum() == pytest.approx(100.0)
