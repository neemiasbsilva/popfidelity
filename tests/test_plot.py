from __future__ import annotations

from pathlib import Path

import pytest

import popfidelity as pf
from popfidelity.examples import toy


def test_the_components_plot_draws_one_row_per_subgroup(tmp_path: Path) -> None:
    pytest.importorskip("matplotlib")
    from popfidelity import plot

    cells = toy()
    groups = pf.score_groups(cells["survey"], cells["M1"])
    figure = plot.components(groups, title="Toy")
    figure.savefig(tmp_path / "components.png")
    assert (tmp_path / "components.png").stat().st_size > 0
    assert len(figure.axes[0].get_yticklabels()) == len(groups)
