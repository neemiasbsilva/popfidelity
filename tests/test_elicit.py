from __future__ import annotations

import json
import math
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pandas as pd
import pytest

import popfidelity as pf
from popfidelity.aggregate import record_cells
from popfidelity.elicit import (
    ContextItem,
    RecordStore,
    build_prompt,
    parse_full_answer,
    profile_ids,
    prompt_records,
    read_config,
    run,
    stable_seed,
    strip_reasoning,
)
from popfidelity.elicit.backends import option_shares
from popfidelity.elicit.backends.base import Capabilities, NtpResult
from popfidelity.elicit.backends.openai_compatible import OpenAICompatibleBackend
from popfidelity.elicit.config import BackendConfig, expand
from popfidelity.elicit.parser import attempt_seed, replicate_seed
from popfidelity.io import read_records
from popfidelity.questions import question_from_mapping

HAPPY = question_from_mapping(
    {
        "id": "happy",
        "text": "Taking all things together, how happy are you? Are you {options}?",
        "options": ["Very happy", "Quite happy", "Not very happy", "Not at all happy"],
    }
)

POLITICS = question_from_mapping(
    {
        "id": "politics",
        "text": "Left or right, from 1 to 3?",
        "ntp_text": "Left or right, from 0 to 2?",
        "answer_style": "plain",
        "answer_suffix": " ",
        "options": [
            {"label": "1", "token": "0"},
            {"label": "2", "token": "1"},
            {"label": "3", "token": "2"},
        ],
    }
)

CONTEXT = (
    ContextItem("year", "What year is it?"),
    ContextItem(
        "sex",
        "What is your gender? Is it 'A. Male' or 'B. Female'?",
        {"Male": "A. Male", "Female": "B. Female"},
    ),
)


def test_prompts_follow_the_machine_bias_interview_format() -> None:
    row = {"year": 2018.0, "sex": "Female"}
    text = build_prompt(row, CONTEXT, HAPPY, "fa")
    assert text == (
        "Question: What year is it?\nAnswer: 2018\n"
        "Question: What is your gender? Is it 'A. Male' or 'B. Female'?\nAnswer: B. Female\n"
        "Question: Taking all things together, how happy are you? Are you 'A. Very happy' or "
        "'B. Quite happy' or 'C. Not very happy' or 'D. Not at all happy'?\nAnswer:"
    )
    assert build_prompt({"year": 2018, "sex": None}, CONTEXT, POLITICS, "ntp").endswith(
        "Question: Left or right, from 0 to 2?\nAnswer: "
    )


def test_next_token_prompts_are_one_per_profile_and_full_answers_one_per_respondent() -> None:
    people = pd.DataFrame(
        {
            "respondent_id": ["a", "b", "c"],
            "year": [2018, 2018, 2019],
            "sex": ["Male", "Male", "Female"],
        }
    )
    assert len(prompt_records(people, CONTEXT, HAPPY, "ntp")) == 2
    full = prompt_records(people, CONTEXT, HAPPY, "fa")
    assert [record.prompt_id for record in full] == ["a", "b", "c"]
    assert profile_ids(people, CONTEXT).nunique() == 2


def test_the_parser_reads_the_first_line_like_the_paper_and_optionally_leniently() -> None:
    assert parse_full_answer("B. Quite happy\nbecause", HAPPY) == "B. Quite happy"
    assert parse_full_answer("2. quite happy", HAPPY) == "B. Quite happy"
    assert parse_full_answer("\nB. Quite happy", HAPPY) is None
    assert parse_full_answer("\n**B. Quite happy.**", HAPPY, lenient=True) == "B. Quite happy"
    assert parse_full_answer("B", HAPPY, lenient=True) == "B. Quite happy"
    assert parse_full_answer("<think>hmm</think>A. Very happy", HAPPY) == "A. Very happy"
    assert parse_full_answer("2", POLITICS) == "2"
    assert strip_reasoning("<think>never closes") == ""


def test_seeds_are_stable_and_replicates_shift_them() -> None:
    assert stable_seed("r1", 20240110) == stable_seed("r1", 20240110)
    assert stable_seed("r1", 20240110) != stable_seed("r2", 20240110)
    assert 0 < stable_seed("anything", 7) < 2**31
    assert replicate_seed(20240110, 3) == 20240112
    assert attempt_seed("r1", 0, 1) != attempt_seed("r1", 1, 1)
    with pytest.raises(ValueError):
        replicate_seed(1, 0)


def test_option_shares_sum_tokens_that_spell_each_option() -> None:
    result = option_shares(
        [
            (" A", math.log(0.5)),
            ("A", math.log(0.1)),
            (" B", math.log(0.2)),
            ("hello", math.log(0.2)),
        ],
        HAPPY,
    )
    assert result.mass == pytest.approx(0.8)
    assert result.shares == pytest.approx(
        {"Very happy": 0.75, "Quite happy": 0.25, "Not very happy": 0.0, "Not at all happy": 0.0}
    )
    assert option_shares([("hello", 0.0)], HAPPY).degenerate


class FakeBackend:
    def __init__(self, mass: float = 0.9, thinking: bool = False) -> None:
        self.mass = mass
        self.thinking = thinking
        self.calls: list[str] = []

    def capabilities(self) -> Capabilities:
        return Capabilities(True, 20, True, True, "fake")

    def ntp(self, prompt: str, question: pf.Question, *, seed: int | None) -> NtpResult:
        self.calls.append("ntp")
        if self.mass == 0:
            return NtpResult(0.0, None, "<think>" if self.thinking else None)
        shares = {label: 1 / len(question.options) for label in question.labels}
        return NtpResult(self.mass, shares, " A")

    def full_answer(
        self, prompt: str, *, seed: int | None, temperature: float | None, max_tokens: int
    ) -> str:
        self.calls.append("fa")
        assert seed is not None
        return "nonsense" if seed % 3 == 0 else "C. Not very happy"

    def describe(self) -> dict[str, Any]:
        return {"kind": "fake"}


def write_config(folder: Path, modes: str = "[ntp, fa]") -> Path:
    (folder / "questions.yaml").write_text(
        "schema_version: 1\nquestions:\n  - id: happy\n    text: 'Happy? {options}'\n"
        "    options: [Very happy, Quite happy, Not very happy, Not at all happy]\n",
        encoding="utf-8",
    )
    pd.DataFrame(
        {
            "respondent_id": [f"r{index}" for index in range(6)],
            "cell_id": ["a", "a", "a", "b", "b", "b"],
            "year": [2018] * 6,
            "sex": ["Male", "Female", "Male", "Female", "Male", "Female"],
        }
    ).to_csv(folder / "people.csv", index=False)
    config = folder / "elicit.yaml"
    config.write_text(
        f"""schema_version: 1
run: fake-run
backend: {{kind: openai_compatible, model: fake, preset: ollama, concurrency: 2}}
questions: questions.yaml
respondents: people.csv
records: ${{RECORDS_DIR:-records}}
context:
  - {{column: year, question: "What year is it?"}}
  - {{column: sex, question: "Gender?", answers: {{Male: A. Male, Female: B. Female}}}}
modes: {modes}
fa: {{temperature: 0.7, max_tokens: 8, attempts: 4}}
probe: {{prompts: 2, min_mass: 0.1}}
""",
        encoding="utf-8",
    )
    return config


def test_a_run_stores_records_resumes_and_aggregates(tmp_path: Path) -> None:
    config = read_config(write_config(tmp_path))
    backend = FakeBackend()
    summaries = run(config, backend=backend)
    assert {(item.mode, item.ok) for item in summaries} == {("ntp", 2), ("fa", 6)}
    calls = len(backend.calls)
    again = run(config, backend=backend)
    assert all(item.requested == 0 for item in again)
    assert len(backend.calls) == calls
    records = read_records(tmp_path / "records" / "fake-run")
    people = pd.read_csv(tmp_path / "people.csv")
    people = people.assign(profile_id=profile_ids(people, config.context))
    question = pf.read_questions(tmp_path / "questions.yaml")["happy"]
    fa = record_cells(records, people, question, "fa")
    assert fa.shares[:, 2].tolist() == [1.0, 1.0]
    ntp = record_cells(records, people, question, "ntp")
    assert ntp.counts is not None
    assert ntp.counts.tolist() == [3.0, 3.0]
    manifest = json.loads(
        (tmp_path / "records" / "fake-run" / "happy" / "manifest.json").read_text()
    )
    assert manifest["modes_run"] == ["ntp", "fa"]
    assert manifest["backend"] == {"kind": "fake"}


def test_an_uninformative_probe_drops_next_token_elicitation(tmp_path: Path) -> None:
    config = read_config(write_config(tmp_path))
    summaries = run(config, backend=FakeBackend(mass=0.0, thinking=True))
    assert [item.mode for item in summaries] == ["fa"]
    manifest = json.loads(
        (tmp_path / "records" / "fake-run" / "happy" / "manifest.json").read_text()
    )
    assert "reasoning tag" in manifest["notes"]["ntp"]
    assert manifest["sampling"]["fa_attempts"] == 3


def test_a_dry_run_counts_prompts_without_a_backend(tmp_path: Path) -> None:
    config = read_config(write_config(tmp_path))
    summaries = run(config, dry_run=True)
    assert {(item.mode, item.prompts) for item in summaries} == {("ntp", 2), ("fa", 6)}


def test_environment_variables_expand_with_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SOME_URL", "http://example")
    assert expand({"a": "${SOME_URL}/v1", "b": ["${MISSING_NAME:-fallback}"]}) == {
        "a": "http://example/v1",
        "b": ["fallback"],
    }


class FakeCompletions:
    def __init__(self, reject: set[str]) -> None:
        self.reject = reject
        self.sent: list[dict[str, Any]] = []

    def create(self, **arguments: Any) -> Any:
        self.sent.append(arguments)
        for name in self.reject:
            if name in arguments:
                raise ValueError(
                    f"Unsupported parameter: '{name}' is not supported with this model."
                )
        if "messages" in arguments and arguments.get("logprobs"):
            tops = [
                SimpleNamespace(token=" C", logprob=math.log(0.6)),
                SimpleNamespace(token="B", logprob=math.log(0.2)),
            ]
            content = [SimpleNamespace(top_logprobs=tops)]
            return SimpleNamespace(
                choices=[SimpleNamespace(logprobs=SimpleNamespace(content=content))]
            )
        if "prompt" in arguments and arguments.get("logprobs"):
            table = [{" A": math.log(0.3), " D": math.log(0.3)}]
            return SimpleNamespace(
                choices=[SimpleNamespace(logprobs=SimpleNamespace(top_logprobs=table))]
            )
        if "messages" in arguments:
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content="C. Not very happy"))]
            )
        return SimpleNamespace(choices=[SimpleNamespace(text=" A. Very happy")])


def fake_client(reject: set[str] | None = None) -> Any:
    completions = FakeCompletions(reject or set())
    return SimpleNamespace(chat=SimpleNamespace(completions=completions), completions=completions)


def test_chat_transport_reads_top_logprobs_and_drops_rejected_parameters() -> None:
    client = fake_client({"seed"})
    backend = OpenAICompatibleBackend(
        BackendConfig(kind="openai_compatible", model="m", preset="ollama"), client=client
    )
    result = backend.ntp("prompt", HAPPY, seed=5)
    assert result.shares == pytest.approx(
        {"Very happy": 0.0, "Quite happy": 0.25, "Not very happy": 0.75, "Not at all happy": 0.0}
    )
    assert backend.capabilities().seed is False
    assert "seed" not in client.chat.completions.sent[-1]
    assert (
        backend.full_answer("prompt", seed=1, temperature=0.7, max_tokens=8) == "C. Not very happy"
    )


def test_completions_transport_and_refused_logprobs() -> None:
    backend = OpenAICompatibleBackend(
        BackendConfig(kind="openai_compatible", model="m", preset="vllm"), client=fake_client()
    )
    assert backend.transport == "completions"
    assert backend.ntp("prompt", HAPPY, seed=1).shares == pytest.approx(
        {"Very happy": 0.5, "Quite happy": 0.0, "Not very happy": 0.0, "Not at all happy": 0.5}
    )
    refusing = OpenAICompatibleBackend(
        BackendConfig(kind="openai_compatible", model="m", preset="openai"),
        client=fake_client({"logprobs"}),
    )
    assert refusing.ntp("prompt", HAPPY, seed=1).degenerate
    assert refusing.capabilities().logprobs is False


def test_record_store_keeps_the_latest_record_per_prompt(tmp_path: Path) -> None:
    store = RecordStore(tmp_path, "run")
    store.append({"question": "q", "mode": "fa", "prompt_id": "p", "status": "failed"})
    store.append(
        {"question": "q", "mode": "fa", "prompt_id": "p", "status": "ok", "result": {"answer": "A"}}
    )
    assert store.done("q", "fa") == {"p"}
    assert store.latest("q", "fa")["p"]["status"] == "ok"
    store.append({"question": "q", "mode": "fa", "prompt_id": "x", "status": "failed"})
    assert store.done("q", "fa", retry_failed=True) == {"p"}
