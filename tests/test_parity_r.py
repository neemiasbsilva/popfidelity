from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.parity_r


def test_python_and_r_agree_on_every_table(repo_root: Path, tmp_path: Path) -> None:
    rscript = shutil.which("Rscript")
    assert rscript is not None
    probe = 'quit(status = !requireNamespace("popfidelity", quietly = TRUE))'
    if subprocess.run([rscript, "-e", probe], check=False).returncode != 0:
        pytest.skip("the popfidelity R package is not installed")
    result = subprocess.run(
        [sys.executable, str(repo_root / "scripts" / "parity.py"), "run", str(tmp_path / "parity")],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
