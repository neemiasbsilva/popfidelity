from __future__ import annotations

import subprocess
import sys
from pathlib import Path


def test_the_sources_carry_no_comments_and_short_public_docstrings(repo_root: Path) -> None:
    result = subprocess.run(
        [sys.executable, str(repo_root / "scripts" / "check_style.py")],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stdout
