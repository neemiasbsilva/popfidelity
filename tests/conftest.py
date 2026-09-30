from __future__ import annotations

import os
import shutil
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

PAPER_REPOSITORY = Path(
    os.environ.get("POPFIDELITY_PAPER_REPOSITORY", ROOT.parent / "TowardsSociallyGroundedAISafety")
)

PAPER_SENTINELS = (
    PAPER_REPOSITORY / "outputs" / "culture" / "population_fidelity_groups.csv",
    PAPER_REPOSITORY
    / "upstream"
    / "extracted"
    / "Machine-Bias-replication"
    / "data"
    / "WVS"
    / "wvs-data.csv",
)


@pytest.fixture
def repo_root() -> Path:
    return ROOT


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    missing_paper = [str(path) for path in PAPER_SENTINELS if not path.exists()]
    rscript = shutil.which("Rscript")
    for item in items:
        if item.get_closest_marker("crosscheck") and missing_paper:
            item.add_marker(pytest.mark.skip(reason=f"paper repository missing {missing_paper}"))
        if item.get_closest_marker("parity_r") and rscript is None:
            item.add_marker(pytest.mark.skip(reason="Rscript is not installed"))
        if item.get_closest_marker("live_api") and os.environ.get("POPFIDELITY_LIVE_API") != "1":
            item.add_marker(pytest.mark.skip(reason="set POPFIDELITY_LIVE_API=1 to call paid APIs"))
        if (
            item.get_closest_marker("live_local")
            and os.environ.get("POPFIDELITY_LIVE_LOCAL") != "1"
        ):
            item.add_marker(pytest.mark.skip(reason="set POPFIDELITY_LIVE_LOCAL=1 to use Ollama"))
