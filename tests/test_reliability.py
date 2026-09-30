from __future__ import annotations

import numpy as np
import pytest

from popfidelity import reliability

KRIPPENDORFF_EXAMPLE = np.array(
    [
        [1, 2, 3, 3, 2, 1, 4, 1, 2, np.nan, np.nan, np.nan],
        [1, 2, 3, 3, 2, 2, 4, 1, 2, 5, np.nan, 3],
        [np.nan, 3, 3, 3, 2, 3, 4, 2, 2, 5, 1, np.nan],
        [1, 2, 3, 3, 2, 4, 4, 1, 2, 5, 1, np.nan],
    ]
)

RATINGS = np.array(
    [[9, 2, 5, 8], [6, 1, 3, 2], [8, 4, 6, 8], [7, 1, 2, 6], [10, 5, 6, 9], [6, 2, 4, 7]],
    dtype=float,
)


@pytest.mark.parametrize(
    ("level", "expected"),
    [
        ("nominal", 0.743421052631579),
        ("ordinal", 0.8153875037548814),
        ("interval", 0.8491071428571428),
        ("ratio", 0.7974027747116121),
    ],
)
def test_krippendorff_alpha_matches_the_reference_example(
    level: reliability.Level, expected: float
) -> None:
    units_by_coders = KRIPPENDORFF_EXAMPLE.T
    assert reliability.krippendorff_alpha(units_by_coders, level) == pytest.approx(
        expected, abs=1e-12
    )


def test_fleiss_kappa_matches_the_textbook_table() -> None:
    table = np.array(
        [
            [0, 0, 0, 0, 14],
            [0, 2, 6, 4, 2],
            [0, 0, 3, 5, 6],
            [0, 3, 9, 2, 0],
            [2, 2, 8, 1, 1],
            [7, 7, 0, 0, 0],
            [3, 2, 6, 3, 0],
            [2, 5, 3, 2, 2],
            [6, 5, 2, 1, 0],
            [0, 2, 2, 3, 7],
        ]
    )
    assert reliability.fleiss_kappa(table) == pytest.approx(0.20993070442195522, abs=1e-12)


@pytest.mark.parametrize(
    ("model", "average", "expected"),
    [
        ("oneway", False, 0.1657417684054755),
        ("agreement", False, 0.28976377952755916),
        ("consistency", False, 0.7148407148407154),
        ("oneway", True, 0.44279713367926876),
        ("agreement", True, 0.6200505475989893),
        ("consistency", True, 0.9093155423770697),
    ],
)
def test_intraclass_correlations_match_shrout_and_fleiss(
    model: reliability.IccModel, average: bool, expected: float
) -> None:
    assert reliability.icc(RATINGS, model, average=average) == pytest.approx(expected, abs=1e-12)


def test_cronbach_alpha_and_spearman_brown() -> None:
    scores = np.array(
        [[3, 4, 3, 5], [2, 2, 3, 3], [4, 5, 4, 5], [1, 2, 2, 1], [3, 3, 4, 4], [5, 4, 5, 5]],
        dtype=float,
    )
    assert reliability.cronbach_alpha(scores) == pytest.approx(0.9413919413919413, abs=1e-12)
    assert reliability.spearman_brown(0.5) == pytest.approx(2 / 3)


def test_noise_to_signal_and_mismatch_rate() -> None:
    assert reliability.noise_to_signal(0.1, 0.2, 0.15) == pytest.approx(2.0)
    assert np.isnan(reliability.noise_to_signal(0.1, 0.2, 0.0))
    assert reliability.mismatch_rate([0, 1, 2, -1], [0, 2, 2, 1]) == pytest.approx(1 / 3)
