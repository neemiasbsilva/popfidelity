from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.skipif(
    sys.platform == "win32", reason="the entry points are bash scripts for Linux and macOS"
)

ENTRY_POINTS = (
    "run.sh",
    "scripts/r_sync.sh",
    "scripts/r_vendor.sh",
    "scripts/bump_version.sh",
    "examples/machine-bias/fetch.sh",
)


@pytest.mark.parametrize("script", ENTRY_POINTS)
def test_every_entry_point_answers_help(repo_root: Path, script: str) -> None:
    result = subprocess.run(
        [str(repo_root / script), "--help"], capture_output=True, text=True, check=False
    )
    assert result.returncode == 0, result.stderr
    assert "Usage:" in result.stdout


@pytest.mark.parametrize(
    "script",
    ("run.sh", "scripts/r_sync.sh", "scripts/r_vendor.sh", "examples/machine-bias/fetch.sh"),
)
def test_unknown_commands_exit_with_a_usage_error(repo_root: Path, script: str) -> None:
    result = subprocess.run(
        [str(repo_root / script), "no-such-command"], capture_output=True, text=True, check=False
    )
    assert result.returncode == 2
    assert "Unknown command: no-such-command" in result.stderr


def test_the_version_bump_rejects_malformed_versions(repo_root: Path) -> None:
    result = subprocess.run(
        [str(repo_root / "scripts" / "bump_version.sh"), "1.2"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 1
    assert "expected a version" in result.stderr


def test_the_r_package_copies_match_their_sources(repo_root: Path) -> None:
    result = subprocess.run(
        [str(repo_root / "scripts" / "r_sync.sh"), "--check"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
