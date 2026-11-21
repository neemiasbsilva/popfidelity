from __future__ import annotations

import math
from typing import Any

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

import popfidelity as pf
from popfidelity import _core

from .reference import distances, fidelity

KINDS = ("dirichlet", "ties", "flat", "binary", "sparse", "counts")


def panel(rng: np.random.Generator, cells: int, options: int, kind: str) -> np.ndarray:
    if kind == "ties":
        base = rng.dirichlet(np.ones(options), size=max(1, cells // 3))
        return base[rng.integers(0, len(base), size=cells)]
    if kind == "flat":
        return np.tile(rng.dirichlet(np.ones(options)), (cells, 1))
    if kind == "binary":
        share = rng.integers(0, 21, size=cells) / 20
        grid = np.zeros((cells, options))
        grid[:, 0] = share
        grid[:, -1] = 1 - share
        return grid
    if kind == "counts":
        answers = rng.integers(2, 9, size=cells)
        grid = np.vstack(
            [rng.multinomial(count, np.full(options, 1 / options)) for count in answers]
        )
        return np.asarray(grid / answers[:, None], dtype=np.float64)
    if kind == "sparse":
        grid = rng.dirichlet(np.full(options, 0.3), size=cells)
        grid[grid < 0.05] = 0.0
        return np.asarray(grid / grid.sum(axis=1, keepdims=True))
    return rng.dirichlet(np.ones(options), size=cells)


def cells(shares: np.ndarray, counts: np.ndarray | None = None) -> pf.Cells:
    labels = tuple(f"c{index:03d}" for index in range(len(shares)))
    options = tuple(f"o{index}" for index in range(shares.shape[1]))
    return pf.Cells(labels=labels, options=options, shares=shares, counts=counts)


def assert_close(
    found: Any, expected: Any, column: str, coefficient: float = 0.0, weakest: float = 0.0
) -> None:
    if isinstance(expected, str) or expected is None or isinstance(expected, bool):
        assert found == expected, column
        return
    if column.endswith("p_value") and abs(coefficient) > 1 - 1e-9:
        return
    if column.split(":")[-1] in {"pfs", "pfs_with_center"} and weakest < 1e-9:
        return
    if column.endswith("p_value"):
        if math.isnan(expected):
            assert math.isnan(found), column
        else:
            assert found == pytest.approx(expected, rel=1e-9, abs=1e-300), column
        return
    if math.isnan(expected):
        assert math.isnan(found), f"{column}: {found} is not NaN"
        return
    assert found == pytest.approx(expected, abs=1e-12, rel=0), column


@settings(max_examples=150, deadline=None)
@given(
    seed=st.integers(0, 2**32 - 1),
    count=st.integers(1, 35),
    options=st.integers(2, 10),
    survey_kind=st.sampled_from(KINDS),
    model_kind=st.sampled_from(KINDS),
)
def test_every_variant_matches_the_numpy_reference(
    seed: int, count: int, options: int, survey_kind: str, model_kind: str
) -> None:
    rng = np.random.default_rng(seed)
    survey_shares = panel(rng, count, options, survey_kind)
    model_shares = panel(rng, count, options, model_kind)
    weights = rng.integers(20, 120, size=count).astype(np.float64)
    survey = cells(survey_shares, weights)
    model = cells(model_shares)
    reading = fidelity.readings(survey_shares, model_shares, weights)
    for variant in pf.VARIANTS:
        found = pf.score(survey, model, variant)
        expected = fidelity.variant_scores(
            reading,
            {
                "dispersion": variant.dispersion,
                "adaptability": variant.adaptability,
                "structure": variant.structure,
                "clipped": variant.clipped,
                "aggregate": variant.aggregate,
                "weighted": variant.weighted,
            },
        )
        assert found["n_cells"] == reading["n_cells"]
        assert found["n_pairs"] == reading["n_pairs"]
        assert found["model_flat"] == reading["model_flat"]
        for name, _ in fidelity.QUANTILES:
            assert_close(found[name], reading[name], name)
        correlations = [expected["rho_structure"], expected["rho_orientation"]]
        weakest = min((abs(value) for value in correlations if not math.isnan(value)), default=0.0)
        for column, value in expected.items():
            assert_close(
                found[column],
                value,
                f"{variant.name}:{column}",
                expected["rho_structure"],
                weakest,
            )


@settings(max_examples=60, deadline=None)
@given(seed=st.integers(0, 2**32 - 1), count=st.integers(2, 12), options=st.integers(2, 9))
def test_distances_match_scipy(seed: int, count: int, options: int) -> None:
    rng = np.random.default_rng(seed)
    first = panel(rng, count, options, "sparse")
    second = panel(rng, count, options, "dirichlet")
    checks = {
        "nemd": [fidelity.nemd(a, b) / 1.0 for a, b in zip(first, second, strict=True)],
        "emd": [distances.emd(a, b) for a, b in zip(first, second, strict=True)],
        "total_variation": [
            distances.total_variation(a, b) for a, b in zip(first, second, strict=True)
        ],
        "kl": [distances.kl(a, b) for a, b in zip(first, second, strict=True)],
        "js_distance": [distances.js_distance(a, b) for a, b in zip(first, second, strict=True)],
        "hellinger": [distances.hellinger(a, b) for a, b in zip(first, second, strict=True)],
        "kolmogorov_smirnov": [
            distances.kolmogorov_smirnov(a, b) for a, b in zip(first, second, strict=True)
        ],
    }
    for metric, expected in checks.items():
        found = _core.distance(metric, first, second)
        np.testing.assert_allclose(
            found, np.asarray(expected, dtype=np.float64), atol=1e-12, err_msg=metric
        )
    np.testing.assert_allclose(
        _core.pairwise("nemd", first), fidelity.pairwise_nemd(first), atol=1e-15, rtol=0
    )
