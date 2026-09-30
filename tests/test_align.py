from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy.spatial.distance import jensenshannon
from scipy.stats import wasserstein_distance

from popfidelity import alignment as align


def test_opinionqa_alignment_is_one_minus_the_scaled_wasserstein_distance() -> None:
    human = np.array([0.1, 0.2, 0.3, 0.4])
    model = np.array([0.4, 0.3, 0.2, 0.1])
    positions = np.array([1.0, 2.0, 3.0, 4.0])
    expected = 1 - wasserstein_distance(positions, positions, human, model) / 3
    assert align.opinionqa_alignment(human, model)[0] == pytest.approx(expected)
    hedged = [1.0, 2.0, 2.5, 3.0]
    distance = wasserstein_distance(hedged, hedged, human, model) / 2
    assert align.opinionqa_alignment(human, model, hedged)[0] == pytest.approx(1 - distance)


def test_representativeness_averages_questions_with_their_own_scales() -> None:
    first = (np.array([0.5, 0.5]), np.array([0.5, 0.5]))
    second = (np.array([1.0, 0.0, 0.0]), np.array([0.0, 0.0, 1.0]))
    assert align.opinionqa_representativeness([first, second]) == pytest.approx(0.5)


def test_steerability_takes_the_best_prompt_per_question() -> None:
    human = [np.array([0.0, 1.0])]
    steered = [np.array([[1.0, 0.0], [0.2, 0.8]])]
    assert align.opinionqa_steerability(human, steered) == pytest.approx(0.8)


def test_consistency_counts_topics_won_by_the_overall_best_group() -> None:
    table = pd.DataFrame({"liberal": [0.9, 0.7, 0.8], "conservative": [0.8, 0.9, 0.6]})
    group, share = align.opinionqa_consistency(table)
    assert group == "liberal"
    assert share == pytest.approx(2 / 3)


def test_globalopinionqa_similarity_uses_the_jensen_shannon_distance() -> None:
    human = np.array([0.6, 0.3, 0.1])
    model = np.array([0.2, 0.5, 0.3])
    assert align.globalopinionqa_similarity(human, model)[0] == pytest.approx(
        1 - jensenshannon(human, model, base=2)
    )
    assert align.globalopinionqa_similarity(human, model, base=np.e)[0] == pytest.approx(
        1 - jensenshannon(human, model)
    )


def test_meister_alignment_reports_its_baselines() -> None:
    human = np.array([[0.7, 0.2, 0.1], [0.4, 0.4, 0.2]])
    found = align.meister_alignment(human, human)
    assert found["total_variation"] == pytest.approx(0.0)
    assert found["majority_baseline"] == pytest.approx(np.mean([0.3, 0.6]))
    uniform = np.mean([0.5 * np.abs(row - 1 / 3).sum() for row in human])
    assert found["uniform_baseline"] == pytest.approx(uniform)


def test_simbench_scores_100_for_a_perfect_match_and_0_for_uniform() -> None:
    human = np.array([[0.7, 0.2, 0.1], [0.1, 0.1, 0.8]])
    assert align.simbench_score(human, human) == pytest.approx(100.0)
    assert align.simbench_score(human, np.full((2, 3), 1 / 3), per_item=True) == pytest.approx(0.0)


def test_the_subpop_noise_floor_is_seeded_and_shrinks_with_respondents() -> None:
    human = np.array([0.1, 0.3, 0.4, 0.2])
    small = align.subpop_noise_floor(human, 30, draws=400, seed=1)
    assert small == align.subpop_noise_floor(human, 30, draws=400, seed=1)
    assert small != align.subpop_noise_floor(human, 30, draws=400, seed=2)
    assert align.subpop_noise_floor(human, 3000, draws=400, seed=1) < small
    assert align.relative_improvement(0.2, 0.4, 0.1) == pytest.approx(2 / 3)


def test_threshold_curve_counts_questions_within_each_distance() -> None:
    curve = align.threshold_curve([0.04, 0.12, 0.3], [0.05, 0.2, 0.5])
    assert curve["share_within"].tolist() == pytest.approx([1 / 3, 2 / 3, 1.0])
    assert len(align.threshold_curve([0.1])) == 21


def test_a_bias_measures_the_pull_of_the_first_label() -> None:
    assert align.a_bias([0.5, 0.25, 0.25]) == pytest.approx(0.5 - 1 / 3)
