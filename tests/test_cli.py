from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from popfidelity.cli import main
from popfidelity.elicit import TokenUsage, backends
from popfidelity.elicit.backends import Capabilities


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
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    counter = SimpleNamespace(count_tokens=lambda text: len(text.split()))
    monkeypatch.setattr(backends, "create", lambda config: counter)
    config = write_config(tmp_path)
    status = main(["elicit", "--config", str(config), "--dry-run", "--token-count"])
    assert status == 0
    out = capsys.readouterr().out
    assert (
        "estimate happy/fa: 2 pending, input 56-168 tokens, output 32-96 tokens "
        "(max_tokens=16, attempts=3)"
    ) in out
    assert "happy/fa: 2 prompts, 2 requested, 0 ok, 0 failed; dry run" in out
    assert not (tmp_path / "records").exists()


def test_elicit_stops_at_its_token_budget(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    config = write_config(tmp_path)
    text = config.read_text(encoding="utf-8").replace(
        "gpt-4.1-mini}", "gpt-4.1-mini, concurrency: 1}"
    )
    config.write_text(text + "budget: {tokens: 1}\n", encoding="utf-8")
    fake = SimpleNamespace(
        full_answer=lambda prompt, **settings: "A. Very happy",
        last_usage=lambda: TokenUsage(10, 5),
        describe=lambda: {"kind": "fake"},
        capabilities=lambda: Capabilities(False, 0, True, True, "fake"),
    )
    monkeypatch.setattr(backends, "create", lambda config: fake)
    assert main(["elicit", "--config", str(config)]) == 3
    assert "used 15 tokens of its budget of 1" in capsys.readouterr().err
    stored = tmp_path / "records" / "cli-test" / "happy" / "fa.jsonl"
    assert len(stored.read_text(encoding="utf-8").splitlines()) == 1
