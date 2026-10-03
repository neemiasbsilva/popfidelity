from __future__ import annotations

from pathlib import Path

import numpy as np

from .cells import Cells

DATA = Path(__file__).parent / "data"

TOY_SURVEY = (0.2, 0.4, 0.6, 0.8)

TOY_MODELS: dict[str, tuple[float, ...]] = {
    "M1": (0.15, 0.25, 0.35, 0.45),
    "M2": (0.0, 0.2, 0.4, 0.6),
    "M3": (0.0, 0.3, 0.6, 0.3),
}


def _binary(shares: tuple[float, ...]) -> Cells:
    labels = tuple("ABCD"[: len(shares)])
    grid = np.array([[share, 1.0 - share] for share in shares])
    return Cells(labels=labels, options=("yes", "no"), shares=grid, question="toy")


def toy() -> dict[str, Cells]:
    """The four-cell binary example of the Population Fidelity paper: the survey and models M1 to
    M3.
    """
    return {
        "survey": _binary(TOY_SURVEY),
        **{name: _binary(shares) for name, shares in TOY_MODELS.items()},
    }


def path(*parts: str) -> Path:
    """Path to a bundled file of the toy or CES example, such as `path("ces", "survey_cells.csv")`;
    `path("ces")` is the example's folder. R's `example_path()` reaches the same files.
    """
    found = DATA.joinpath(*parts)
    if not found.exists():
        raise FileNotFoundError(f"popfidelity bundles no example file {'/'.join(parts)}")
    return found


def synthetic(
    cells: int = 60,
    options: int = 5,
    *,
    shrink: float = 0.5,
    concentration: float = 2.0,
    seed: int = 0,
) -> dict[str, Cells]:
    """A random survey with models of known fidelity: shrunk toward the centre, collapsed onto it,
    and swapped.
    """
    rng = np.random.default_rng(seed)
    survey_shares = rng.dirichlet(np.full(options, concentration), size=cells)
    centre = survey_shares.mean(axis=0)
    labels = tuple(f"cell{index:03d}" for index in range(cells))
    names = tuple(f"option{index + 1}" for index in range(options))
    counts = rng.integers(20, 200, size=cells).astype(np.float64)

    def build(shares: np.ndarray, weights: np.ndarray | None = None) -> Cells:
        return Cells(labels, names, shares, weights, "synthetic")

    order = rng.permutation(cells)
    return {
        "survey": build(survey_shares, counts),
        "shrink": build(centre + shrink * (survey_shares - centre)),
        "collapse": build(np.tile(centre, (cells, 1))),
        "swap": build(survey_shares[order]),
    }
