from __future__ import annotations

import os
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, cast

import yaml

from ..errors import SpecError
from ..questions import Mode
from .prompts import ContextItem

SCHEMA_VERSION = 1

DEFAULT_SEED = 20_240_110

VARIABLE = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-([^}]*))?\}")

BackendKind = Literal["openai_compatible", "ollama", "anthropic", "google", "transformers"]


def expand(value: Any) -> Any:
    """Replaces `${NAME}` and `${NAME:-default}` with environment values, recursively."""
    if isinstance(value, str):
        return VARIABLE.sub(lambda found: os.environ.get(found[1], found[2] or ""), value)
    if isinstance(value, Mapping):
        return {key: expand(item) for key, item in value.items()}
    if isinstance(value, list):
        return [expand(item) for item in value]
    return value


@dataclass(frozen=True, slots=True)
class BackendConfig:
    """Which model answers and through which endpoint."""

    kind: BackendKind
    model: str
    preset: str | None = None
    base_url: str | None = None
    api_key_env: str | None = None
    transport: Literal["chat", "completions"] | None = None
    concurrency: int = 4
    options: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class ElicitConfig:
    """Everything one elicitation run needs: backend, questions, respondents, interview context and
    sampling.
    """

    run: str
    backend: BackendConfig
    questions: Path
    ask: tuple[str, ...]
    respondents: Path
    context: tuple[ContextItem, ...]
    records: Path
    respondent: str = "respondent_id"
    cell: str = "cell_id"
    modes: tuple[Mode, ...] = ("ntp", "fa")
    seed: int = DEFAULT_SEED
    replicate: int = 1
    top_logprobs: int = 20
    fa_temperature: float | None = 0.7
    fa_max_tokens: int = 12
    fa_attempts: int = 50
    lenient_parser: bool = False
    probe_prompts: int = 32
    probe_min_mass: float = 0.10
    degrade_to_fa: bool = True
    degenerate_attempts: int = 3
    budget_tokens: int | None = None


def _path(base: Path, value: Any) -> Path:
    candidate = Path(str(value)).expanduser()
    return candidate if candidate.is_absolute() else (base / candidate).resolve()


def config_from_mapping(raw: Mapping[str, Any], base: Path) -> ElicitConfig:
    """Builds a run configuration from parsed YAML, resolving paths against `base`."""
    raw = expand(raw)
    version = raw.get("schema_version", SCHEMA_VERSION)
    if version != SCHEMA_VERSION:
        raise SpecError(f"elicitation config version {version} is not {SCHEMA_VERSION}")
    for required in ("run", "backend", "questions", "respondents", "context"):
        if required not in raw:
            raise SpecError(f"an elicitation config needs {required!r}")
    backend = dict(raw["backend"])
    known = {"kind", "model", "preset", "base_url", "api_key_env", "transport", "concurrency"}
    kind = str(backend.get("kind", "openai_compatible"))
    if kind not in {"openai_compatible", "ollama", "anthropic", "google", "transformers"}:
        raise SpecError(f"unknown backend kind {kind!r}")
    if "model" not in backend:
        raise SpecError("the backend needs a model")
    transport = backend.get("transport")
    if transport not in (None, "chat", "completions"):
        raise SpecError("transport must be 'chat' or 'completions'")
    entries = raw["context"]
    if isinstance(entries, str):
        with _path(base, entries).open(encoding="utf-8") as handle:
            entries = expand(yaml.safe_load(handle))
    if not isinstance(entries, Sequence) or isinstance(entries, str):
        raise SpecError("context must be a list or the path of a YAML list")
    context = tuple(
        ContextItem(
            column=str(entry["column"]),
            question=str(entry["question"]),
            answers={str(key): str(value) for key, value in (entry.get("answers") or {}).items()},
        )
        for entry in entries
    )
    modes = tuple(cast(Mode, mode) for mode in raw.get("modes", ("ntp", "fa")))
    if not modes or any(mode not in ("ntp", "fa") for mode in modes):
        raise SpecError("modes must be a non-empty list of 'ntp' and 'fa'")
    ntp = raw.get("ntp") or {}
    fa = raw.get("fa") or {}
    probe = raw.get("probe") or {}
    budget = raw.get("budget") or {}
    budget_tokens = None if budget.get("tokens") is None else int(budget["tokens"])
    if budget_tokens is not None and budget_tokens < 1:
        raise SpecError("budget.tokens must be a positive number of tokens")
    ask = raw.get("ask")
    options = {key: value for key, value in backend.items() if key not in known}
    top_logprobs = int(ntp.get("top_logprobs", options.get("top_logprobs", 20)))
    options["top_logprobs"] = top_logprobs
    return ElicitConfig(
        run=str(raw["run"]),
        backend=BackendConfig(
            kind=cast(BackendKind, kind),
            model=str(backend["model"]),
            preset=None if backend.get("preset") is None else str(backend["preset"]),
            base_url=backend.get("base_url") or None,
            api_key_env=backend.get("api_key_env") or None,
            transport=transport,
            concurrency=int(backend.get("concurrency", 4)),
            options=options,
        ),
        questions=_path(base, raw["questions"]),
        ask=() if ask is None else tuple(str(name) for name in ask),
        respondents=_path(base, raw["respondents"]),
        context=context,
        records=_path(base, raw.get("records", "records")),
        respondent=str(raw.get("respondent_id", "respondent_id")),
        cell=str(raw.get("cell", "cell_id")),
        modes=modes,
        seed=int(raw.get("seed", DEFAULT_SEED)),
        replicate=int(raw.get("replicate", 1)),
        top_logprobs=top_logprobs,
        fa_temperature=None
        if fa.get("temperature", 0.7) is None
        else float(fa.get("temperature", 0.7)),
        fa_max_tokens=int(fa.get("max_tokens", 12)),
        fa_attempts=int(fa.get("attempts", 50)),
        lenient_parser=str(fa.get("parser", "strict")) == "lenient",
        probe_prompts=int(probe.get("prompts", 32)),
        probe_min_mass=float(probe.get("min_mass", 0.10)),
        degrade_to_fa=bool(probe.get("degrade_to_fa", True)),
        degenerate_attempts=int(probe.get("degenerate_attempts", 3)),
        budget_tokens=budget_tokens,
    )


def read_config(path: str | Path) -> ElicitConfig:
    """Reads an elicitation YAML config; relative paths resolve against the config's folder."""
    location = Path(path)
    with location.open(encoding="utf-8") as handle:
        raw = yaml.safe_load(handle)
    if not isinstance(raw, Mapping):
        raise SpecError(f"{path} is not an elicitation config")
    return config_from_mapping(raw, location.resolve().parent)
