from __future__ import annotations

import re
import shlex
import textwrap
from pathlib import Path

import pandas as pd
import pytest

from popfidelity import examples
from popfidelity.cli import main

QUICKSTARTS = ("README.md", "docs/getting-started.md")
CES_FAMILIES = ["population", "gender", "age", "race", "education"]


def code_blocks(document: Path, language: str) -> list[str]:
    text = document.read_text(encoding="utf-8")
    pattern = rf"^( *)```{language}\n(.*?)^\1```"
    found = re.findall(pattern, text, re.MULTILINE | re.DOTALL)
    return [textwrap.dedent(body) for _, body in found]


@pytest.mark.parametrize("document", QUICKSTARTS)
def test_the_python_quickstart_runs_outside_the_repository(
    repo_root: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, document: str
) -> None:
    source = "\n".join(code_blocks(repo_root / document, "python"))
    monkeypatch.chdir(tmp_path)
    namespace: dict[str, object] = {}
    exec(compile(source, document, "exec"), namespace)
    groups = namespace["groups"]
    assert isinstance(groups, pd.DataFrame)
    assert list(dict.fromkeys(groups["group"])) == CES_FAMILIES


@pytest.mark.parametrize("document", QUICKSTARTS)
def test_the_command_line_quickstart_runs_outside_the_repository(
    repo_root: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, document: str
) -> None:
    blocks = [
        block
        for block in code_blocks(repo_root / document, "bash")
        if "popfidelity fetch-example ces" in block
    ]
    assert len(blocks) == 1
    monkeypatch.chdir(tmp_path)
    for line in blocks[0].replace("\\\n", " ").splitlines():
        command = shlex.split(line)
        assert command[0] == "popfidelity"
        assert main(command[1:]) == 0, line
    assert sorted(found.name for found in (tmp_path / "ces").iterdir()) == [
        "facets.yaml",
        "model_cells.csv",
        "questions.yaml",
        "survey_cells.csv",
    ]
    groups = pd.read_csv(tmp_path / "scores" / "groups.csv")
    assert list(dict.fromkeys(groups["group"])) == CES_FAMILIES


def test_a_missing_example_file_is_named() -> None:
    with pytest.raises(FileNotFoundError, match=re.escape("ces/nothing.csv")):
        examples.path("ces", "nothing.csv")
