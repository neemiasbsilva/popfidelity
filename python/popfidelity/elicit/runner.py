from __future__ import annotations

import hashlib
import os
import threading
import time
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from typing import Any, cast

import pandas as pd

from .. import _core
from ..errors import SpecError
from ..questions import Mode, Question, read_questions
from . import backends
from .backends.base import Backend, Capabilities, NtpResult, TokenUsage
from .config import ElicitConfig
from .parser import attempt_seed, parse_full_answer, replicate_seed, sha256_text
from .prompts import PromptRecord, prompt_records
from .records import RecordStore


@dataclass(frozen=True, slots=True)
class RunSummary:
    """What one question and mode of a run produced."""

    question: str
    mode: Mode
    prompts: int
    requested: int
    ok: int
    failed: int
    probe_mass: float | None
    note: str = ""


@dataclass(frozen=True, slots=True)
class TokenEstimate:
    """A pre-run token projection for one question and mode; `max_tokens`/`attempts` echo the `fa:`
    config driving the worst case.
    """

    question: str
    mode: Mode
    prompts: int
    pending: int
    input_tokens_low: int | None
    input_tokens_high: int | None
    output_tokens_low: int | None
    output_tokens_high: int | None
    max_tokens: int
    attempts: int
    lenient_parser: bool
    note: str = ""


class BudgetReached(RuntimeError):
    """Raised when a run's requests have used the token budget set in its config."""


def _usage_from(backend: Backend) -> TokenUsage | None:
    getter = getattr(backend, "last_usage", None)
    return getter() if getter is not None else None


class _Metered:
    def __init__(self, backend: Backend, tokens: int) -> None:
        self.backend = backend
        self.tokens = tokens
        self.used = 0
        self._lock = threading.Lock()

    def _check(self) -> None:
        if self.used >= self.tokens:
            raise BudgetReached(
                f"the run's requests used {self.used} tokens of its budget of {self.tokens}"
            )

    def _charge(self) -> None:
        usage = _usage_from(self.backend)
        if usage is not None:
            with self._lock:
                self.used += usage.input_tokens + usage.output_tokens

    def capabilities(self) -> Capabilities:
        return self.backend.capabilities()

    def ntp(self, prompt: str, question: Question, *, seed: int | None) -> NtpResult:
        self._check()
        result = self.backend.ntp(prompt, question, seed=seed)
        self._charge()
        return result

    def full_answer(
        self, prompt: str, *, seed: int | None, temperature: float | None, max_tokens: int
    ) -> str:
        self._check()
        text = self.backend.full_answer(
            prompt, seed=seed, temperature=temperature, max_tokens=max_tokens
        )
        self._charge()
        return text

    def last_usage(self) -> TokenUsage | None:
        return _usage_from(self.backend)

    def describe(self) -> dict[str, Any]:
        return self.backend.describe()


def _sum_usage(entries: Sequence[TokenUsage]) -> dict[str, int] | None:
    if not entries:
        return None
    return {
        "input_tokens": sum(entry.input_tokens for entry in entries),
        "output_tokens": sum(entry.output_tokens for entry in entries),
        "cache_creation_input_tokens": sum(entry.cache_creation_input_tokens for entry in entries),
        "cache_read_input_tokens": sum(entry.cache_read_input_tokens for entry in entries),
    }


def _aggregate_usage(
    store: RecordStore, question: str, modes: Sequence[Mode]
) -> dict[str, int] | None:
    totals = {
        "input_tokens": 0,
        "output_tokens": 0,
        "cache_creation_input_tokens": 0,
        "cache_read_input_tokens": 0,
    }
    seen = False
    for mode in modes:
        for record in store.latest(question, mode).values():
            usage = record.get("usage")
            if not usage:
                continue
            seen = True
            for key in totals:
                totals[key] += usage.get(key, 0)
    return totals if seen else None


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def _file_digest(path: os.PathLike[str] | str) -> str:
    with open(path, "rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def _respondents(config: ElicitConfig) -> pd.DataFrame:
    suffix = config.respondents.suffix.lower()
    if suffix == ".parquet":
        return pd.read_parquet(config.respondents)
    return pd.read_csv(config.respondents, float_precision="round_trip")


def _probe(
    backend: Backend, records: Sequence[PromptRecord], question: Question, config: ElicitConfig
) -> tuple[float, str | None]:
    sample = list(records[: config.probe_prompts])
    if not sample:
        return 0.0, None
    seed = replicate_seed(config.seed, config.replicate)
    results = [backend.ntp(record.text, question, seed=seed) for record in sample]
    tops = [result.top_token for result in results if result.top_token]
    thinking = next((token for token in tops if "think" in token.lower()), None)
    return sum(result.mass for result in results) / len(results), thinking


def _ntp_record(
    backend: Backend, record: PromptRecord, question: Question, config: ElicitConfig
) -> dict[str, Any]:
    started = time.perf_counter()
    seed = replicate_seed(config.seed, config.replicate)
    usage = None
    try:
        result = backend.ntp(record.text, question, seed=seed)
        error = None
        usage = _usage_from(backend)
    except BudgetReached:
        raise
    except Exception as failure:
        result = None
        error = f"{type(failure).__name__}: {failure}"
    status = "ok" if result is not None and not result.degenerate else "failed"
    return {
        "question": record.question,
        "mode": "ntp",
        "prompt_id": record.prompt_id,
        "profile_id": record.profile_id,
        "status": status,
        "error": error
        if result is None
        else (None if status == "ok" else "no answer token in the top log-probabilities"),
        "result": None
        if result is None
        else {"mass": result.mass, "shares": result.shares, "top_token": result.top_token},
        "seed": seed,
        "attempt_count": 1,
        "usage": _sum_usage([usage] if usage else []),
        "duration_ms": round(1000 * (time.perf_counter() - started), 3),
    }


def _fa_record(
    backend: Backend, record: PromptRecord, question: Question, config: ElicitConfig, attempts: int
) -> dict[str, Any]:
    started = time.perf_counter()
    seed = replicate_seed(config.seed, config.replicate)
    history: list[dict[str, Any]] = []
    answer: str | None = None
    error: str | None = None
    usages: list[TokenUsage] = []
    for attempt in range(attempts):
        draw = attempt_seed(record.prompt_id, attempt, seed)
        try:
            text = backend.full_answer(
                record.text,
                seed=draw,
                temperature=config.fa_temperature,
                max_tokens=config.fa_max_tokens,
            )
        except BudgetReached:
            raise
        except Exception as failure:
            error = f"{type(failure).__name__}: {failure}"
            history.append({"index": attempt, "seed": draw, "error": error})
            continue
        usage = _usage_from(backend)
        if usage is not None:
            usages.append(usage)
        parsed = parse_full_answer(text, question, lenient=config.lenient_parser)
        history.append(
            {
                "index": attempt,
                "seed": draw,
                "raw_text": text,
                "parsed": parsed,
                "usage": _sum_usage([usage] if usage else []),
            }
        )
        if parsed is not None:
            answer = parsed
            break
    return {
        "question": record.question,
        "mode": "fa",
        "prompt_id": record.prompt_id,
        "profile_id": record.profile_id,
        "status": "ok" if answer is not None else "failed",
        "error": None if answer is not None else (error or "no parsable answer"),
        "result": None if answer is None else {"answer": answer},
        "seed": history[0]["seed"] if history else None,
        "attempt_count": len(history),
        "attempts": history,
        "usage": _sum_usage(usages),
        "duration_ms": round(1000 * (time.perf_counter() - started), 3),
    }


def _request(
    backend: Backend,
    question: Question,
    config: ElicitConfig,
    mode: Mode,
    attempts: int,
    record: PromptRecord,
) -> dict[str, Any]:
    if mode == "ntp":
        body = _ntp_record(backend, record, question, config)
    else:
        body = _fa_record(backend, record, question, config, attempts)
    return {
        "run": config.run,
        "replicate": config.replicate,
        "prompt": {"text": record.text, "sha256": sha256_text(record.text)},
        "created_at": _now(),
        **body,
    }


def run(
    config: ElicitConfig,
    *,
    limit: int | None = None,
    modes: Sequence[Mode] | None = None,
    retry_failed: bool = False,
    dry_run: bool = False,
    backend: Backend | None = None,
    progress: Callable[[str], None] | None = None,
) -> list[RunSummary]:
    """Elicits every configured question and mode, resuming from stored records; returns one summary
    per mode. Raises `BudgetReached` once the requests have used `budget.tokens`.
    """
    questions = read_questions(config.questions)
    names = config.ask or tuple(questions)
    people = _respondents(config)
    if limit is not None:
        people = people.head(limit)
    chosen = tuple(modes or config.modes)
    store = RecordStore(config.records, config.run)
    endpoint = backend
    if endpoint is None and not dry_run:
        endpoint = backends.create(config.backend)
    if endpoint is not None and not dry_run and config.budget_tokens is not None:
        if getattr(endpoint, "last_usage", None) is None:
            raise SpecError("a token budget needs a backend that reports token usage")
        endpoint = _Metered(endpoint, config.budget_tokens)
    say = progress or (lambda message: None)
    summaries: list[RunSummary] = []
    for name in names:
        question = questions[name]
        plan = {
            mode: prompt_records(
                people, config.context, question, mode, respondent=config.respondent
            )
            for mode in chosen
        }
        if dry_run or endpoint is None:
            for mode, records in plan.items():
                pending = [
                    record
                    for record in records
                    if record.prompt_id not in store.done(name, mode, retry_failed=retry_failed)
                ]
                summaries.append(
                    RunSummary(name, mode, len(records), len(pending), 0, 0, None, "dry run")
                )
            continue
        probe_mass: float | None = None
        notes: dict[str, str] = {}
        attempts = config.fa_attempts
        finished_ntp = (
            store.done(name, "ntp", retry_failed=retry_failed) if "ntp" in plan else set()
        )
        waiting = "ntp" in plan and any(
            record.prompt_id not in finished_ntp for record in plan["ntp"]
        )
        if waiting:
            probe_mass, thinking = _probe(endpoint, plan["ntp"], question, config)
            uninformative = probe_mass < config.probe_min_mass
            if uninformative and config.degrade_to_fa:
                reason = (
                    "first token is a reasoning tag"
                    if thinking
                    else "answer tokens carry too little mass"
                )
                notes["ntp"] = f"skipped: {reason} (mean mass {probe_mass:.3f})"
                plan.pop("ntp")
                attempts = min(attempts, config.degenerate_attempts)
                say(f"{name}: next-token elicitation skipped, {reason}")
        for mode, records in plan.items():
            finished = store.done(name, mode, retry_failed=retry_failed)
            pending = [record for record in records if record.prompt_id not in finished]
            say(f"{name}/{mode}: {len(pending)} of {len(records)} prompts to request")

            reached: BudgetReached | None = None
            with ThreadPoolExecutor(max_workers=max(1, config.backend.concurrency)) as pool:
                futures = [
                    pool.submit(_request, endpoint, question, config, mode, attempts, record)
                    for record in pending
                ]
                for future in futures:
                    try:
                        store.append(future.result())
                    except BudgetReached as stop:
                        reached = stop
            if reached is not None:
                raise reached
            latest = store.latest(name, mode)
            summaries.append(
                RunSummary(
                    name,
                    mode,
                    len(records),
                    len(pending),
                    sum(1 for item in latest.values() if item.get("status") == "ok"),
                    sum(1 for item in latest.values() if item.get("status") == "failed"),
                    probe_mass if mode == "ntp" else None,
                    notes.get(mode, ""),
                )
            )
        store.write_manifest(
            name,
            {
                "run": config.run,
                "question": name,
                "replicate": config.replicate,
                "seed": config.seed,
                "replicate_seed": replicate_seed(config.seed, config.replicate),
                "modes_requested": list(chosen),
                "modes_run": [mode for mode in chosen if mode in plan],
                "notes": notes,
                "probe": {
                    "prompts": config.probe_prompts,
                    "mean_mass": probe_mass,
                    "min_mass": config.probe_min_mass,
                },
                "sampling": {
                    "fa_temperature": config.fa_temperature,
                    "fa_max_tokens": config.fa_max_tokens,
                    "fa_attempts": attempts,
                    "top_logprobs": config.top_logprobs,
                    "lenient_parser": config.lenient_parser,
                },
                "backend": endpoint.describe(),
                "capabilities": asdict(endpoint.capabilities()),
                "usage": _aggregate_usage(store, name, [mode for mode in chosen if mode in plan]),
                "respondents": os.path.relpath(
                    config.respondents, store.manifest_path(name).parent
                ),
                "respondents_sha256": _file_digest(config.respondents),
                "respondent_sample": len(people),
                "context_columns": [item.column for item in config.context],
                "library_version": _core.version(),
                "updated_at": _now(),
            },
        )
    return summaries


def estimate(
    config: ElicitConfig,
    *,
    limit: int | None = None,
    modes: Sequence[Mode] | None = None,
    retry_failed: bool = False,
    backend: Backend | None = None,
) -> list[TokenEstimate]:
    """Projects input/output tokens for the pending prompts of every configured question and mode,
    without calling the backend to answer them. `_low` assumes the first `fa` attempt parses;
    `_high` assumes every attempt is spent. `ntp` always costs one token, so low equals high.
    """
    questions = read_questions(config.questions)
    names = config.ask or tuple(questions)
    people = _respondents(config)
    if limit is not None:
        people = people.head(limit)
    chosen = tuple(modes or config.modes)
    store = RecordStore(config.records, config.run)
    endpoint = backend if backend is not None else backends.create(config.backend)
    counter = getattr(endpoint, "count_tokens", None)
    results: list[TokenEstimate] = []
    for name in names:
        question = questions[name]
        for mode in chosen:
            records = prompt_records(
                people, config.context, question, mode, respondent=config.respondent
            )
            finished = store.done(name, mode, retry_failed=retry_failed)
            pending = [record for record in records if record.prompt_id not in finished]
            per_prompt = None if counter is None else [counter(record.text) for record in pending]
            if per_prompt is None or any(count is None for count in per_prompt):
                results.append(
                    TokenEstimate(
                        name,
                        mode,
                        len(records),
                        len(pending),
                        None,
                        None,
                        None,
                        None,
                        config.fa_max_tokens,
                        config.fa_attempts,
                        config.lenient_parser,
                        "backend has no count_tokens (or tiktoken isn't installed)",
                    )
                )
                continue
            single = sum(cast(list[int], per_prompt))
            if mode == "ntp":
                results.append(
                    TokenEstimate(
                        name,
                        mode,
                        len(records),
                        len(pending),
                        single,
                        single,
                        len(pending),
                        len(pending),
                        config.fa_max_tokens,
                        config.fa_attempts,
                        config.lenient_parser,
                    )
                )
                continue
            results.append(
                TokenEstimate(
                    name,
                    mode,
                    len(records),
                    len(pending),
                    single,
                    single * config.fa_attempts,
                    len(pending) * config.fa_max_tokens,
                    len(pending) * config.fa_max_tokens * config.fa_attempts,
                    config.fa_max_tokens,
                    config.fa_attempts,
                    config.lenient_parser,
                )
            )
    return results
