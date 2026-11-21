from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import popfidelity as pf
from popfidelity.examples import toy


def test_the_paper_toy_models_share_accuracy_and_centre_but_not_fidelity() -> None:
    examples = toy()
    survey = examples.pop("survey")
    tied = pf.Variant(round_pairs=10)
    expected = {
        "M1": (0.5, 1.0, 0.4 ** (1 / 3), "adaptability"),
        "M2": (1.0, 1.0, 0.8 ** (1 / 3), "accuracy"),
        "M3": (1.0, 0.0, 0.0, "structure"),
    }
    for name, model in examples.items():
        found = pf.score(survey, model, tied)
        adaptability, structure, fidelity, binding = expected[name]
        assert found["e_mean_nemd"] == pytest.approx(0.2, abs=1e-12)
        assert found["score_accuracy"] == pytest.approx(0.8, abs=1e-12)
        assert found["score_center"] == pytest.approx(0.8, abs=1e-12)
        assert found["score_adaptability"] == pytest.approx(adaptability, abs=1e-12)
        assert found["rho_structure"] == pytest.approx(structure, abs=1e-12)
        assert found["pfs"] == pytest.approx(fidelity, abs=1e-12)
        assert found["binding_component"] == binding


def test_the_reported_toy_values_round_to_the_appendix() -> None:
    examples = toy()
    survey = examples["survey"]
    tied = pf.Variant(round_pairs=10)
    assert f"{pf.score(survey, examples['M1'], tied)['pfs']:.2f}" == "0.74"
    assert f"{pf.score(survey, examples['M2'], tied)['pfs']:.2f}" == "0.93"


def test_the_example_files_reproduce_the_stored_scores(repo_root: Path) -> None:
    folder = repo_root / "examples" / "toy"
    questions = pf.read_questions(folder / "questions.yaml")
    survey = pd.read_csv(folder / "data" / "survey_cells.csv")
    models = pd.read_csv(folder / "data" / "model_cells.csv")
    expected = pd.read_csv(folder / "expected" / "population.csv")
    tied = pf.Variant(round_pairs=10)
    for row in expected.itertuples(index=False):
        name = str(row.question)
        question = questions[name]
        reference = pf.Cells.from_long(survey, question=name, options=question.labels)
        block = models[models["source"].eq(row.source)]
        model = pf.Cells.from_long(block, question=name, options=question.labels)
        found = pf.score(reference, model, tied)
        for column in (
            "e_mean_nemd",
            "score_accuracy",
            "score_adaptability",
            "score_structure",
            "pfs",
        ):
            assert found[column] == pytest.approx(getattr(row, column), abs=1e-12), column
        assert found["binding_component"] == row.binding_component
        for column in ("rho_structure", "rho_orientation"):
            if bool(pd.isna(getattr(row, column))):
                assert np.isnan(found[column]), column
            else:
                assert found[column] == pytest.approx(getattr(row, column), abs=1e-12), column
