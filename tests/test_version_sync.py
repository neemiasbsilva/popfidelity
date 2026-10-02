from __future__ import annotations

import re
import tomllib
from pathlib import Path

import yaml

import popfidelity as pf


def workspace_version(repo_root: Path) -> str:
    manifest = tomllib.loads((repo_root / "Cargo.toml").read_text(encoding="utf-8"))
    return str(manifest["workspace"]["package"]["version"])


def test_every_package_carries_the_workspace_version(repo_root: Path) -> None:
    version = workspace_version(repo_root)
    assert pf.__version__ == version
    description = (repo_root / "r" / "DESCRIPTION").read_text(encoding="utf-8")
    assert re.search(rf"^Version: {re.escape(version)}$", description, re.MULTILINE)
    for manifest in ("r/src/rust/Cargo.toml", "r/src/rust/core/Cargo.toml"):
        package = tomllib.loads((repo_root / manifest).read_text(encoding="utf-8"))["package"]
        assert package["version"] == version, manifest
    citation = yaml.safe_load((repo_root / "CITATION.cff").read_text(encoding="utf-8"))
    assert str(citation["version"]) == version


def test_the_changelog_opens_with_the_current_version(repo_root: Path) -> None:
    changelog = (repo_root / "CHANGELOG.md").read_text(encoding="utf-8")
    first = re.search(r"^## \[(?P<version>[^\]]+)\]", changelog, re.MULTILINE)
    assert first is not None
    assert first["version"] in {workspace_version(repo_root), "Unreleased"}
