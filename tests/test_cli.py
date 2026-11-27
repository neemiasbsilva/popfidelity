from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from popfidelity.cli import main
from popfidelity.elicit import TokenUsage, backends, read_config, run
from popfidelity.elicit.backends import Capabilities

from .test_elicit import FakeBackend
from .test_elicit import write_config as write_fake_config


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


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_cells_table(path: Path, shares: dict[str, float], counts: dict[str, int]) -> None:
    rows = [
        {"cell_id": cell, "question": "q", "option": option, "share": share, "n": counts[cell]}
        for cell, high in shares.items()
        for option, share in (("lo", 1 - high), ("hi", high))
    ]
    pd.DataFrame(rows).to_csv(path, index=False)


def test_score_writes_a_manifest_that_names_inputs_and_dropped_cells(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    survey, model = tmp_path / "survey.csv", tmp_path / "model.csv"
    write_cells_table(survey, dict(a=0.1, b=0.3, c=0.5, d=0.7, e=0.9), dict.fromkeys("abcde", 50))
    write_cells_table(model, dict(a=0.2, b=0.3, c=0.6, d=0.6), dict(a=30, b=30, c=30, d=5))
    sidecar = tmp_path / "model.csv.provenance.json"
    sidecar.write_text(
        json.dumps(
            {
                "run": "r1",
                "cells_sha256": sha256(model),
                "records_directory": "records/r1",
                "records_files": {"q/fa.jsonl": "0" * 64},
            }
        ),
        encoding="utf-8",
    )
    arguments = ["--survey", str(survey), "--model", str(model), "--min-valid", "20"]
    assert main(["score", *arguments, "--out", str(tmp_path / "scores")]) == 0
    manifest = json.loads((tmp_path / "scores" / "score_manifest.json").read_text())
    assert manifest["inputs"]["survey"]["sha256"] == sha256(survey)
    assert manifest["inputs"]["model"]["sha256"] == sha256(model)
    assert manifest["inputs"]["questions"] is None
    (note,) = manifest["retention"]
    assert note["dropped_not_in_model"] == ["e"]
    assert note["dropped_below_min_valid"] == ["d"]
    assert note["scored_cells"] == 3
    assert manifest["model_provenance"]["matches_model_file"] is True
    assert main(["report", "--groups", str(tmp_path / "scores" / "groups.csv")]) == 0
    out = capsys.readouterr().out
    assert "## Provenance" in out
    assert "1 survey cells dropped as absent from the model, 1 for fewer than 20" in out
    assert "Elicitation run `r1`: 1 record files hashed" in out
    write_cells_table(model, dict(a=0.2, b=0.4, c=0.6, d=0.6), dict(a=30, b=30, c=30, d=5))
    assert main(["score", *arguments, "--out", str(tmp_path / "again")]) == 0
    again = json.loads((tmp_path / "again" / "score_manifest.json").read_text())
    assert again["inputs"]["model"]["sha256"] != manifest["inputs"]["model"]["sha256"]
    assert again["model_provenance"]["matches_model_file"] is False


def test_aggregate_records_writes_a_provenance_file_beside_the_cells(tmp_path: Path) -> None:
    config = write_fake_config(tmp_path, "[fa]")
    run(read_config(config), backend=FakeBackend())
    out = tmp_path / "cells.csv"
    assert main(["aggregate", "records", "--config", str(config), "--out", str(out)]) == 0
    found = json.loads((tmp_path / "cells.csv.provenance.json").read_text())
    assert found["run"] == "fake-run"
    assert found["cells_sha256"] == sha256(out)
    assert found["config"]["sha256"] == sha256(config)
    assert {"happy/fa.jsonl", "happy/manifest.json"} <= set(found["records_files"])
