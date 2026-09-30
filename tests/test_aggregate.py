from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import popfidelity as pf
from popfidelity.aggregate import fa_cells, ntp_cells, retain, survey_cells
from popfidelity.questions import question_from_mapping

QUESTION = question_from_mapping(
    {"id": "happy", "text": "Happy? {options}", "options": ["Very", "Quite", "Not"]}
)

NUMERIC = question_from_mapping(
    {"id": "scale", "text": "Scale?", "answer_style": "plain", "options": ["1", "2", "3"]}
)


def respondents() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "respondent_id": ["r1", "r2", "r3", "r4", "r5"],
            "cell_id": ["a", "a", "a", "b", "b"],
            "profile_id": ["p1", "p1", "p2", "p3", "p3"],
            "happy": ["Very", "Quite", None, "Not", "Not"],
            "weight": [1.0, 3.0, 1.0, 1.0, 1.0],
        }
    )


def test_survey_shares_average_valid_answers_and_count_them() -> None:
    cells = survey_cells(respondents(), QUESTION)
    assert cells.labels == ("a", "b")
    np.testing.assert_allclose(cells.shares, [[0.5, 0.5, 0.0], [0.0, 0.0, 1.0]])
    assert cells.counts is not None
    np.testing.assert_allclose(cells.counts, [2.0, 2.0])
    weighted = survey_cells(respondents(), QUESTION, weight="weight")
    np.testing.assert_allclose(weighted.shares[0], [0.25, 0.75, 0.0])


def test_unknown_survey_answers_fail_and_numeric_answers_normalise() -> None:
    answers = pd.Series(["Very", "Elated", None, "Not", "Not"], dtype=object)
    people = respondents().assign(happy=answers)
    with pytest.raises(pf.SpecError, match="Elated"):
        survey_cells(people, QUESTION)
    numbers = pd.DataFrame({"cell_id": ["a", "a"], "scale": [1.0, 3.0]})
    np.testing.assert_allclose(survey_cells(numbers, NUMERIC).shares, [[0.5, 0.0, 0.5]])


def test_full_answers_join_respondents_and_match_canonical_strings() -> None:
    answers = pd.DataFrame(
        {"respondent_id": ["r1", "r2", "r4"], "answer": ["a. very", "B. Quite", "C. Not"]}
    )
    cells = fa_cells(answers, respondents(), QUESTION)
    np.testing.assert_allclose(cells.shares, [[0.5, 0.5, 0.0], [0.0, 0.0, 1.0]])
    assert cells.counts is not None
    np.testing.assert_allclose(cells.counts, [2.0, 1.0])
    with pytest.raises(pf.SpecError, match="canonical"):
        fa_cells(answers.assign(answer=["maybe", "B. Quite", "C. Not"]), respondents(), QUESTION)


def test_next_token_shares_are_averaged_over_each_cells_respondents() -> None:
    profiles = pd.DataFrame(
        {"profile_id": ["p1", "p2"], "Very": [0.6, 0.0], "Quite": [0.4, 0.5], "Not": [0.0, 0.5]}
    )
    cells = ntp_cells(profiles, respondents(), QUESTION)
    assert cells.labels == ("a",)
    np.testing.assert_allclose(cells.shares, [[0.4, 0.43333333333333335, 0.16666666666666666]])
    assert cells.counts is not None
    np.testing.assert_allclose(cells.counts, [3.0])


def test_retention_keeps_cells_with_enough_answers_in_every_model() -> None:
    survey = survey_cells(respondents(), QUESTION)
    answers = pd.DataFrame(
        {"respondent_id": ["r1", "r2", "r4"], "answer": ["A. Very", "A. Very", "C. Not"]}
    )
    model = fa_cells(answers, respondents(), QUESTION)
    kept_survey, kept = retain(survey, {"fa": model}, min_valid=2)
    assert kept_survey.labels == kept["fa"].labels == ("a",)
