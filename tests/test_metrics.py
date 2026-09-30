from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.distance import squareform

import popfidelity as pf
from popfidelity import metrics


def test_every_metric_name_resolves_and_is_symmetric_where_it_should_be() -> None:
    rng = np.random.default_rng(0)
    first = rng.dirichlet(np.ones(5), size=6)
    second = rng.dirichlet(np.ones(5), size=6)
    asymmetric = {"kl", "chi_square_divergence", "sd_ratio"}
    for name in metrics.NAMES:
        forward = metrics.distance(first, second, name)
        assert forward.shape == (6,)
        if name not in asymmetric:
            np.testing.assert_allclose(
                forward, metrics.distance(second, first, name), atol=1e-14, err_msg=name
            )


def test_identical_distributions_are_at_distance_zero() -> None:
    rng = np.random.default_rng(1)
    shares = rng.dirichlet(np.ones(4), size=5)
    for name in (
        "nemd",
        "emd",
        "total_variation",
        "kl",
        "js_divergence",
        "hellinger",
        "kolmogorov_smirnov",
        "mmd",
        "energy_distance",
    ):
        np.testing.assert_allclose(
            metrics.distance(shares, shares, name), 0.0, atol=1e-7, err_msg=name
        )


def test_emd_is_nemd_times_k_minus_one_and_positions_rescale_wasserstein() -> None:
    rng = np.random.default_rng(2)
    first = rng.dirichlet(np.ones(7), size=4)
    second = rng.dirichlet(np.ones(7), size=4)
    np.testing.assert_allclose(
        metrics.distance(first, second, "emd"), 6 * metrics.distance(first, second, "nemd")
    )
    spread = metrics.distance(first, second, "wasserstein", positions=2 * np.arange(7))
    np.testing.assert_allclose(spread, 2 * metrics.distance(first, second, "emd"))
    normalised = metrics.distance(
        first, second, "normalised_wasserstein", positions=2 * np.arange(7)
    )
    np.testing.assert_allclose(normalised, metrics.distance(first, second, "nemd"))


def test_one_row_broadcasts_against_many() -> None:
    rng = np.random.default_rng(3)
    many = rng.dirichlet(np.ones(3), size=4)
    one = np.array([0.2, 0.3, 0.5])
    np.testing.assert_allclose(
        metrics.distance(many, one), [metrics.distance(row, one)[0] for row in many]
    )


def test_pairwise_square_form_matches_scipy() -> None:
    rng = np.random.default_rng(4)
    shares = rng.dirichlet(np.ones(4), size=6)
    np.testing.assert_allclose(
        metrics.pairwise(shares, form="square"), squareform(metrics.pairwise(shares))
    )


def test_unknown_metrics_and_bad_positions_fail() -> None:
    shares = np.array([[0.5, 0.5]])
    with pytest.raises(pf.FidelityError, match="unknown metric"):
        metrics.distance(shares, shares, "nope")
    with pytest.raises(pf.FidelityError, match="increase"):
        metrics.distance(shares, shares, "wasserstein", positions=[1, 0])


def test_entropy_summaries() -> None:
    uniform = np.full((1, 4), 0.25)
    assert metrics.entropy(uniform)[0] == pytest.approx(2.0)
    assert metrics.normalised_entropy(uniform)[0] == pytest.approx(1.0)
    assert metrics.effective_categories(uniform)[0] == pytest.approx(4.0)
    assert metrics.collision(uniform)[0] == pytest.approx(0.25)
    assert metrics.modal_concentration(np.array([[0.1, 0.7, 0.2]]))[0] == pytest.approx(0.7)


def test_every_registry_reference_resolves_in_the_bibliography(repo_root: Path) -> None:
    text = (repo_root / "docs" / "references.bib").read_text(encoding="utf-8")
    keys = set(re.findall(r"@\w+\{([^,\s]+),", text))
    registry = metrics.registry()
    cited = {
        key
        for column in ("origin", "applied")
        for value in registry[column]
        for key in value.split(", ")
        if key
    }
    benchmarks = metrics.benchmarks()
    cited |= {key for value in benchmarks["reference"] for key in value.split(", ") if key}
    assert sorted(cited - keys) == []
    assert registry["id"].is_unique
    assert set(registry["tier"]) <= {"1", "2", "3", "R"}
    implemented = registry[registry["tier"].eq("1")]
    assert (implemented["python"] != "").all()
    assert (implemented["r"] != "").all()


def test_every_bibliography_entry_can_be_traced(repo_root: Path) -> None:
    text = (repo_root / "docs" / "references.bib").read_text(encoding="utf-8")
    entries = re.split(r"\n(?=@)", text.strip())
    for entry in entries:
        key = re.match(r"@\w+\{([^,]+),", entry)
        assert key is not None, entry[:60]
        traced = any(field in entry for field in ("doi = ", "eprint = ", "url = ", "No DOI"))
        assert traced, key.group(1)
