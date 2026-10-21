from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from popfidelity.cli import main


def write_config(folder: Path) -> Path:
    (folder / "questions.yaml").write_text(
        "schema_version: 1\nquestions:\n  - id: happy\n    text: 'Happy? {options}'\n"
        "    options: [Very happy, Quite happy, Not very happy, Not at all happy]\n",
        encoding="utf-8",
    )
    pd.DataFrame({"respondent_id": ["r0", "r1"], "year": [2018, 2018]}).to_csv(
        folder / "people.csv", index=False
    )
    config = folder / "elicit.yaml"
    config.write_text(
        f"""schema_version: 1
run: cli-test
backend: {{kind: openai_compatible, preset: openai, model: gpt-4.1-mini}}
questions: questions.yaml
respondents: people.csv
records: {folder / "records"}
context:
  - {{column: year, question: "What year is it?"}}
modes: [fa]
fa: {{max_tokens: 16, attempts: 3}}
""",
        encoding="utf-8",
    )
    return config


def test_elicit_dry_run_token_count_prints_an_estimate_without_calling_the_backend(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    config = write_config(tmp_path)
    status = main(["elicit", "--config", str(config), "--dry-run", "--token-count"])
    assert status == 0
    out = capsys.readouterr().out
    assert "estimate happy/fa:" in out
    assert "happy/fa: 2 prompts, 2 requested, 0 ok, 0 failed; dry run" in out
    assert not (tmp_path / "records").exists()
