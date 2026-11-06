from __future__ import annotations

import dataclasses
import json
import math
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pandas as pd
import pytest

import popfidelity as pf
from popfidelity.aggregate import record_cells
from popfidelity.elicit import (
    BudgetReached,
    ContextItem,
    ElicitConfig,
    RecordStore,
    build_prompt,
    estimate,
    parse_full_answer,
    profile_ids,
    prompt_records,
    read_config,
    run,
    stable_seed,
    strip_reasoning,
)
from popfidelity.elicit.backends import create, option_shares
from popfidelity.elicit.backends.anthropic import AnthropicBackend
from popfidelity.elicit.backends.base import Capabilities, NtpResult, TokenUsage
from popfidelity.elicit.backends.openai_compatible import OpenAICompatibleBackend
from popfidelity.elicit.config import BackendConfig, expand
from popfidelity.elicit.parser import attempt_seed, replicate_seed
from popfidelity.errors import SpecError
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


def test_the_parser_maps_a_leading_number_to_the_letter_of_that_option() -> None:
    letters = question_from_mapping(
        {"id": "ten", "text": "{options}", "options": [f"o{index}" for index in range(1, 11)]}
    )
    assert parse_full_answer("10. o10", letters) == "J. o10"
    assert parse_full_answer("1. o1", letters) == "A. o1"
    assert parse_full_answer("11. o10", letters) is None
    without_i = question_from_mapping(
        {
            "id": "god",
            "text": "{options}",
            "options": [
                {"label": str(number), "canonical": f"{letter}. {number}", "token": f" {letter}"}
                for number, letter in zip(range(1, 11), "ABCDEFGHJK", strict=True)
            ],
        }
    )
    assert parse_full_answer("9. 9", without_i) == "J. 9"
    assert parse_full_answer("10. 10", without_i) == "K. 10"
    assert parse_full_answer("I. 9", without_i) is None


def test_the_parser_strips_a_restated_answer_label_from_chat_models() -> None:
    assert parse_full_answer("Answer: B. Quite happy", HAPPY) == "B. Quite happy"
    assert parse_full_answer("answer -B. Quite happy", HAPPY) == "B. Quite happy"
    assert parse_full_answer("Answer:  **B. Quite happy**", HAPPY, lenient=True) == "B. Quite happy"
    assert parse_full_answer("Answer: B", HAPPY, lenient=True) == "B. Quite happy"
    assert parse_full_answer("Answers: B. Quite happy", HAPPY) is None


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


def test_the_probe_answers_become_records_and_are_not_asked_twice(tmp_path: Path) -> None:
    config = read_config(write_config(tmp_path, modes="[ntp]"))
    backend = FakeBackend()
    run(config, limit=1, backend=backend)
    assert backend.calls == ["ntp"]
    summaries = run(config, backend=backend)
    assert backend.calls == ["ntp", "ntp"]
    assert [(item.requested, item.ok) for item in summaries] == [(1, 2)]
    stored = tmp_path / "records" / "fake-run" / "happy" / "ntp.jsonl"
    assert len(stored.read_text(encoding="utf-8").splitlines()) == 2


class BarrierBackend(FakeBackend):
    def __init__(self, parties: int) -> None:
        super().__init__()
        self.barrier = threading.Barrier(parties, timeout=5)

    def ntp(self, prompt: str, question: pf.Question, *, seed: int | None) -> NtpResult:
        self.barrier.wait()
        return super().ntp(prompt, question, seed=seed)


def test_the_probe_asks_its_prompts_concurrently(tmp_path: Path) -> None:
    config = read_config(write_config(tmp_path, modes="[ntp]"))
    backend = BarrierBackend(parties=2)
    assert [item.ok for item in run(config, backend=backend)] == [2]
    assert backend.calls == ["ntp", "ntp"]


class FailingBackend(FakeBackend):
    def ntp(self, prompt: str, question: pf.Question, *, seed: int | None) -> NtpResult:
        raise RuntimeError("401: invalid key")


def test_a_failing_probe_request_stops_the_run(tmp_path: Path) -> None:
    config = read_config(write_config(tmp_path, modes="[ntp]"))
    with pytest.raises(RuntimeError, match="invalid key"):
        run(config, backend=FailingBackend())


class UsageBackend(FakeBackend):
    def last_usage(self) -> TokenUsage:
        return TokenUsage(10, 5)


def budget_config(folder: Path, tokens: int) -> ElicitConfig:
    path = write_config(folder, modes="[ntp]")
    text = (
        path.read_text(encoding="utf-8")
        .replace("concurrency: 2", "concurrency: 1")
        .replace("prompts: 2", "prompts: 1")
    )
    path.write_text(text + f"budget: {{tokens: {tokens}}}\n", encoding="utf-8")
    return read_config(path)


def test_a_token_budget_stops_the_run_and_keeps_its_records(tmp_path: Path) -> None:
    config = budget_config(tmp_path, 10)
    backend = UsageBackend()
    with pytest.raises(BudgetReached, match="used 15 tokens of its budget of 10"):
        run(config, backend=backend)
    assert backend.calls == ["ntp"]
    stored = tmp_path / "records" / "fake-run" / "happy" / "ntp.jsonl"
    assert len(stored.read_text(encoding="utf-8").splitlines()) == 1


def test_a_token_budget_needs_a_backend_that_reports_usage(tmp_path: Path) -> None:
    with pytest.raises(SpecError, match="reports token usage"):
        run(budget_config(tmp_path, 40), backend=FakeBackend())


def test_a_token_budget_must_be_positive(tmp_path: Path) -> None:
    with pytest.raises(SpecError, match="positive"):
        budget_config(tmp_path, 0)


def test_a_second_replicate_needs_its_own_run_name(tmp_path: Path) -> None:
    config = read_config(write_config(tmp_path))
    run(config, backend=FakeBackend())
    second = dataclasses.replace(config, replicate=2)
    backend = FakeBackend()
    with pytest.raises(SpecError, match="holds replicate 1"):
        run(second, backend=backend)
    assert backend.calls == []
    assert run(dataclasses.replace(second, run="fake-run-2"), backend=backend)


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
        self.usage: Any = None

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
                choices=[SimpleNamespace(logprobs=SimpleNamespace(content=content))],
                usage=self.usage,
            )
        if "prompt" in arguments and arguments.get("logprobs"):
            table = [{" A": math.log(0.3), " D": math.log(0.3)}]
            return SimpleNamespace(
                choices=[SimpleNamespace(logprobs=SimpleNamespace(top_logprobs=table))],
                usage=self.usage,
            )
        if "messages" in arguments:
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content="C. Not very happy"))],
                usage=self.usage,
            )
        return SimpleNamespace(choices=[SimpleNamespace(text=" A. Very happy")], usage=self.usage)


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
    with pytest.warns(RuntimeWarning, match="rejected logprobs"):
        assert refusing.ntp("prompt", HAPPY, seed=1).degenerate
    assert refusing.capabilities().logprobs is False


class LimitError(Exception):
    def __init__(self, message: str, param: str | None) -> None:
        super().__init__(message)
        self.param = param


class CappedCompletions(FakeCompletions):
    def __init__(self, message: str, param: str | None) -> None:
        super().__init__(set())
        self.message = message
        self.param = param

    def create(self, **arguments: Any) -> Any:
        if arguments.get("top_logprobs", 0) > 5:
            self.sent.append(arguments)
            raise LimitError(self.message, self.param)
        return super().create(**arguments)


@pytest.mark.parametrize(
    ("message", "param"),
    [
        ("Invalid value for 'top_logprobs': must be less than or equal to 5.", "top_logprobs"),
        (
            "Error code: 400 - {'error': {'message': 'Provider returned error', 'metadata': "
            '{\'raw\': \'{"code":"invalid_parameter_error","param":null,'
            '"message":"Range of top_logprobs should be [0, 5]"}\'}}}',
            None,
        ),
    ],
)
def test_a_top_logprobs_limit_lowers_the_request_and_keeps_logprobs(
    message: str, param: str | None
) -> None:
    completions = CappedCompletions(message, param)
    client = SimpleNamespace(chat=SimpleNamespace(completions=completions))
    backend = OpenAICompatibleBackend(
        BackendConfig(kind="openai_compatible", model="m", preset="openai"), client=client
    )
    assert not backend.ntp("prompt", HAPPY, seed=1).degenerate
    assert completions.sent[0]["top_logprobs"] == 20
    assert completions.sent[-1]["top_logprobs"] == 5
    assert completions.sent[-1]["logprobs"] is True
    assert backend.capabilities() == Capabilities(True, 5, True, True, "chat", ())


def test_a_rejected_top_logprobs_is_dropped_without_logprobs() -> None:
    client = fake_client({"top_logprobs"})
    backend = OpenAICompatibleBackend(
        BackendConfig(kind="openai_compatible", model="m", preset="ollama"), client=client
    )
    backend.ntp("prompt", HAPPY, seed=1)
    assert backend.capabilities().dropped == ("top_logprobs",)
    assert backend.capabilities().logprobs is True
    assert client.chat.completions.sent[-1]["logprobs"] is True


def test_the_configured_top_logprobs_reach_the_request(tmp_path: Path) -> None:
    path = write_config(tmp_path)
    path.write_text(path.read_text(encoding="utf-8") + "ntp: {top_logprobs: 7}\n", encoding="utf-8")
    config = read_config(path)
    client = fake_client()
    create(config.backend, client=client).ntp("prompt", HAPPY, seed=1)
    assert config.top_logprobs == 7
    assert client.chat.completions.sent[-1]["top_logprobs"] == 7


class ThinkingCompletions:
    def __init__(self, tokens: list[tuple[str, dict[str, float]]]) -> None:
        self.tokens = tokens
        self.sent: list[dict[str, Any]] = []

    def create(self, **arguments: Any) -> Any:
        self.sent.append(arguments)
        if "messages" not in arguments:
            logprobs = SimpleNamespace(
                tokens=[token for token, _ in self.tokens],
                top_logprobs=[table for _, table in self.tokens],
            )
            return SimpleNamespace(choices=[SimpleNamespace(logprobs=logprobs)], usage=None)
        content = [
            SimpleNamespace(
                token=token,
                logprob=max(table.values()),
                top_logprobs=[
                    SimpleNamespace(token=key, logprob=value) for key, value in table.items()
                ],
            )
            for token, table in self.tokens
        ]
        return SimpleNamespace(
            choices=[SimpleNamespace(logprobs=SimpleNamespace(content=content))], usage=None
        )


def thinking_backend(
    opening: list[str], preset: str, options: dict[str, Any]
) -> tuple[OpenAICompatibleBackend, ThinkingCompletions]:
    answer = (" C", {" C": math.log(0.6), "B": math.log(0.2)})
    tokens = [(token, {token: math.log(0.9)}) for token in opening] + [answer, (".", {".": 0.0})]
    completions = ThinkingCompletions(tokens)
    client = SimpleNamespace(chat=SimpleNamespace(completions=completions), completions=completions)
    config = BackendConfig(kind="openai_compatible", model="m", preset=preset, options=options)
    return OpenAICompatibleBackend(config, client=client), completions


@pytest.mark.parametrize(
    "opening",
    [
        ["<think>", "Hmm", "</think>", "\n\n"],
        ["<think>", "Hmm", "</think>", "<|message|>"],
        [" ", "\n"],
        [],
    ],
)
@pytest.mark.parametrize("preset", ["openai", "vllm"])
def test_a_longer_ntp_limit_reads_the_first_answer_token(opening: list[str], preset: str) -> None:
    backend, completions = thinking_backend(opening, preset, {"ntp_max_tokens": 64})
    result = backend.ntp("prompt", HAPPY, seed=1)
    assert completions.sent[-1][backend.limit_parameter] == 64
    assert result.top_token == " C"
    assert result.shares == pytest.approx(
        {"Very happy": 0.0, "Quite happy": 0.25, "Not very happy": 0.75, "Not at all happy": 0.0}
    )
    assert backend.describe()["ntp_max_tokens"] == 64


def test_the_default_ntp_limit_reads_the_first_generated_token() -> None:
    backend, completions = thinking_backend(["\n"], "openai", {})
    result = backend.ntp("prompt", HAPPY, seed=1)
    assert completions.sent[-1]["max_completion_tokens"] == 1
    assert result.top_token == "\n"
    assert result.degenerate


def test_an_answer_that_never_leaves_the_thinking_is_degenerate() -> None:
    completions = ThinkingCompletions([("</think>", {"</think>": 0.0})])
    backend = OpenAICompatibleBackend(
        BackendConfig(
            kind="openai_compatible", model="m", preset="openai", options={"ntp_max_tokens": 8}
        ),
        client=SimpleNamespace(chat=SimpleNamespace(completions=completions)),
    )
    assert backend.ntp("prompt", HAPPY, seed=1).degenerate


def test_extra_body_and_drop_shape_every_request() -> None:
    routing = {
        "provider": {"order": ["provider-name"], "allow_fallbacks": False},
        "reasoning": {"enabled": False},
    }
    client = fake_client()
    backend = OpenAICompatibleBackend(
        BackendConfig(
            kind="openai_compatible",
            model="m",
            preset="openrouter",
            options={"extra_body": routing, "drop": ["seed"]},
        ),
        client=client,
    )
    assert not backend.ntp("prompt", HAPPY, seed=1).degenerate
    backend.full_answer("prompt", seed=2, temperature=0.7, max_tokens=8)
    for sent in client.chat.completions.sent:
        assert "seed" not in sent
        assert sent["extra_body"] == routing
    assert backend.capabilities().seed is False
    assert backend.describe()["extra_body"] == routing
    assert backend.describe()["drop"] == ["seed"]


def test_drop_names_only_optional_parameters() -> None:
    with pytest.raises(ValueError, match="messages"):
        OpenAICompatibleBackend(
            BackendConfig(
                kind="openai_compatible", model="m", preset="openai", options={"drop": ["messages"]}
            ),
            client=fake_client(),
        )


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


def test_openai_backend_reports_usage_from_the_response(monkeypatch: pytest.MonkeyPatch) -> None:
    client = fake_client()
    client.chat.completions.usage = SimpleNamespace(prompt_tokens=11, completion_tokens=3)
    backend = OpenAICompatibleBackend(
        BackendConfig(kind="openai_compatible", model="m", preset="ollama"), client=client
    )
    assert backend.last_usage() is None
    backend.full_answer("prompt", seed=1, temperature=0.7, max_tokens=8)
    assert backend.last_usage() == TokenUsage(input_tokens=11, output_tokens=3)


def test_openai_backend_reports_reasoning_and_cached_tokens_and_cost() -> None:
    client = fake_client()
    client.chat.completions.usage = SimpleNamespace(
        prompt_tokens=100,
        completion_tokens=40,
        prompt_tokens_details=SimpleNamespace(cached_tokens=64),
        completion_tokens_details={"reasoning_tokens": 30},
        cost=0.0012,
    )
    backend = OpenAICompatibleBackend(
        BackendConfig(kind="openai_compatible", model="m", preset="openrouter"), client=client
    )
    backend.full_answer("prompt", seed=1, temperature=0.7, max_tokens=8)
    assert backend.last_usage() == TokenUsage(
        input_tokens=100,
        output_tokens=40,
        cache_read_input_tokens=64,
        reasoning_tokens=30,
        cost=0.0012,
    )


class BilledBackend(FakeBackend):
    def last_usage(self) -> TokenUsage:
        return TokenUsage(10, 5, reasoning_tokens=3, cost=0.25)


def test_records_and_manifests_sum_reasoning_tokens_and_cost(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from popfidelity.cli import _print_actual_usage

    config = read_config(write_config(tmp_path, modes="[ntp]"))
    run(config, backend=BilledBackend())
    folder = tmp_path / "records" / "fake-run" / "happy"
    record = json.loads((folder / "ntp.jsonl").read_text(encoding="utf-8").splitlines()[0])
    assert record["usage"]["reasoning_tokens"] == 3
    assert record["usage"]["cost"] == 0.25
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["usage"] == {
        "input_tokens": 20,
        "output_tokens": 10,
        "cache_creation_input_tokens": 0,
        "cache_read_input_tokens": 0,
        "reasoning_tokens": 6,
        "cost": 0.5,
    }
    _print_actual_usage(config, ["happy"])
    assert "output 10 tokens (6 reasoning), cost $0.5000 as reported" in capsys.readouterr().out


def test_each_worker_thread_reads_the_usage_of_its_own_call() -> None:
    client = fake_client()
    backend = OpenAICompatibleBackend(
        BackendConfig(kind="openai_compatible", model="m", preset="ollama"), client=client
    )
    client.chat.completions.usage = SimpleNamespace(prompt_tokens=11, completion_tokens=3)
    backend.full_answer("prompt", seed=1, temperature=0.7, max_tokens=8)

    def worker() -> TokenUsage | None:
        client.chat.completions.usage = SimpleNamespace(prompt_tokens=99, completion_tokens=9)
        backend.full_answer("prompt", seed=2, temperature=0.7, max_tokens=8)
        return backend.last_usage()

    with ThreadPoolExecutor(max_workers=1) as pool:
        assert pool.submit(worker).result() == TokenUsage(input_tokens=99, output_tokens=9)
    assert backend.last_usage() == TokenUsage(input_tokens=11, output_tokens=3)
    backend.dropped.add("logprobs")
    backend.ntp("prompt", HAPPY, seed=1)
    assert backend.last_usage() is None


def test_openai_backend_counts_tokens_with_tiktoken() -> None:
    pytest.importorskip("tiktoken")
    backend = OpenAICompatibleBackend(
        BackendConfig(kind="openai_compatible", model="gpt-4.1-mini", preset="openai"),
        client=fake_client(),
    )
    assert backend.count_tokens("hello world") == 2


def test_openai_backend_count_tokens_is_none_without_tiktoken(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import builtins

    real_import = builtins.__import__

    def blocked(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "tiktoken":
            raise ImportError("no tiktoken here")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", blocked)
    backend = OpenAICompatibleBackend(
        BackendConfig(kind="openai_compatible", model="m", preset="openai"), client=fake_client()
    )
    assert backend.count_tokens("hello world") is None


class FakeAnthropicMessages:
    def __init__(self) -> None:
        self.sent: list[dict[str, Any]] = []

    def create(self, **arguments: Any) -> Any:
        self.sent.append(arguments)
        return SimpleNamespace(
            content=[SimpleNamespace(type="text", text="C. Not very happy")],
            stop_reason="end_turn",
            usage=SimpleNamespace(
                input_tokens=20,
                output_tokens=5,
                cache_creation_input_tokens=0,
                cache_read_input_tokens=15,
            ),
        )

    def count_tokens(self, **arguments: Any) -> Any:
        return SimpleNamespace(input_tokens=42)


def test_anthropic_backend_counts_tokens_and_reports_usage() -> None:
    client = SimpleNamespace(messages=FakeAnthropicMessages())
    backend = AnthropicBackend(
        BackendConfig(kind="anthropic", model="claude-haiku-4-5"), client=client
    )
    assert backend.count_tokens("hello world") == 42
    assert backend.last_usage() is None
    text = backend.full_answer("hello world", seed=None, temperature=None, max_tokens=64)
    assert text == "C. Not very happy"
    assert backend.last_usage() == TokenUsage(
        input_tokens=20, output_tokens=5, cache_creation_input_tokens=0, cache_read_input_tokens=15
    )
    backend.ntp("hello world", HAPPY, seed=None)
    assert backend.last_usage() is None


class CountingBackend:
    """A fake backend that only offers `count_tokens`, for `estimate()` tests."""

    def capabilities(self) -> Capabilities:
        return Capabilities(False, 0, False, False, "fake")

    def ntp(self, prompt: str, question: pf.Question, *, seed: int | None) -> NtpResult:
        raise AssertionError("estimate() must not call the backend to answer prompts")

    def full_answer(
        self, prompt: str, *, seed: int | None, temperature: float | None, max_tokens: int
    ) -> str:
        raise AssertionError("estimate() must not call the backend to answer prompts")

    def describe(self) -> dict[str, Any]:
        return {"kind": "counting-fake"}

    def count_tokens(self, text: str) -> int:
        return len(text.split())


def test_estimate_projects_tokens_without_calling_the_backend(tmp_path: Path) -> None:
    config = read_config(write_config(tmp_path, modes="[fa]"))
    results = estimate(config, backend=CountingBackend())
    assert len(results) == 1
    only = results[0]
    assert (only.question, only.mode, only.prompts, only.pending) == ("happy", "fa", 6, 6)
    assert only.max_tokens == 8
    assert only.attempts == 4
    assert only.input_tokens_low is not None
    assert only.input_tokens_high == only.input_tokens_low * 4
    assert only.output_tokens_low == 6 * 8
    assert only.output_tokens_high == 6 * 8 * 4


def test_estimate_without_a_counter_reports_no_token_totals(tmp_path: Path) -> None:
    config = read_config(write_config(tmp_path, modes="[fa]"))
    results = estimate(config, backend=FakeBackend())
    assert results[0].input_tokens_low is None
    assert "no count_tokens" in results[0].note


def test_estimate_counts_the_ntp_output_limit(tmp_path: Path) -> None:
    path = write_config(tmp_path, modes="[ntp]")
    text = path.read_text(encoding="utf-8").replace(
        "concurrency: 2}", "concurrency: 2, ntp_max_tokens: 64}"
    )
    path.write_text(text, encoding="utf-8")
    only = estimate(read_config(path), backend=CountingBackend())[0]
    assert (only.output_tokens_low, only.output_tokens_high) == (2, 2 * 64)
