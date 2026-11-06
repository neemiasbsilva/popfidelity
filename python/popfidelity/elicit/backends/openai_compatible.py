from __future__ import annotations

import os
import re
import warnings
from collections.abc import Sequence
from typing import Any

from ...questions import Question
from ..config import BackendConfig
from .base import Capabilities, LastUsage, NtpResult, TokenUsage, option_shares

PRESETS: dict[str, dict[str, Any]] = {
    "openai": {
        "base_url": "https://api.openai.com/v1",
        "api_key_env": "OPENAI_API_KEY",
        "transport": "chat",
        "limit_parameter": "max_completion_tokens",
    },
    "vllm": {
        "base_url": "http://localhost:8000/v1",
        "api_key_env": "VLLM_API_KEY",
        "transport": "completions",
    },
    "ollama": {"base_url": "http://localhost:11434/v1", "api_key_env": None, "transport": "chat"},
    "llamacpp": {
        "base_url": "http://localhost:8080/v1",
        "api_key_env": None,
        "transport": "completions",
    },
    "hf-router": {
        "base_url": "https://router.huggingface.co/v1",
        "api_key_env": "HF_TOKEN",
        "transport": "chat",
        "max_top_logprobs": 5,
    },
    "tgi": {
        "base_url": "http://localhost:8080/v1",
        "api_key_env": None,
        "transport": "chat",
        "max_top_logprobs": 5,
    },
    "openrouter": {
        "base_url": "https://openrouter.ai/api/v1",
        "api_key_env": "OPENROUTER_API_KEY",
        "transport": "chat",
    },
    "together": {
        "base_url": "https://api.together.xyz/v1",
        "api_key_env": "TOGETHER_API_KEY",
        "transport": "chat",
    },
    "fireworks": {
        "base_url": "https://api.fireworks.ai/inference/v1",
        "api_key_env": "FIREWORKS_API_KEY",
        "transport": "chat",
    },
    "deepseek": {
        "base_url": "https://api.deepseek.com",
        "api_key_env": "DEEPSEEK_API_KEY",
        "transport": "chat",
    },
    "gemini-openai": {
        "base_url": "https://generativelanguage.googleapis.com/v1beta/openai/",
        "api_key_env": "GEMINI_API_KEY",
        "transport": "chat",
    },
}

OPTIONAL = ("temperature", "seed", "logprobs", "top_logprobs", "reasoning_effort")

UNSUPPORTED = re.compile(
    r"(unsupported|not supported|does not support|unknown|unrecognized|invalid)", re.IGNORECASE
)


UPPER_BOUND = re.compile(
    r"(?:less than or equal to|<=|at most|up to)\s*(\d+)"
    r"|\[\s*\d+\s*,\s*(\d+)\s*\]"
    r"|between\s+\d+\s+and\s+(\d+)",
    re.IGNORECASE,
)


def _names(error: Exception, parameter: str) -> bool:
    param = getattr(error, "param", None)
    if param:
        return bool(param == parameter)
    return re.search(rf"(?<!\w){re.escape(parameter)}(?!\w)", str(error)) is not None


TEMPLATE_TOKEN = re.compile(r"<\|[^|]*\|>")


def _answer_position(tokens: Sequence[str]) -> int | None:
    closes = [index for index, token in enumerate(tokens) if "</think" in token.lower()]
    for index in range(closes[-1] + 1 if closes else 0, len(tokens)):
        text = tokens[index].strip()
        if text and not TEMPLATE_TOKEN.fullmatch(text):
            return index
    return None


def _detail(usage: Any, group: str, name: str) -> int:
    details = getattr(usage, group, None)
    if isinstance(details, dict):
        return int(details.get(name) or 0)
    return int(getattr(details, name, 0) or 0)


def _cost(usage: Any) -> float | None:
    cost = getattr(usage, "cost", None)
    return None if cost is None else float(cost)


def _unsupported(error: Exception, parameter: str) -> bool:
    return _names(error, parameter) and bool(UNSUPPORTED.search(str(error)))


def _upper_bound(error: Exception) -> int | None:
    found = UPPER_BOUND.search(str(error))
    if found is None:
        return None
    return int(next(group for group in found.groups() if group is not None))


class OpenAICompatibleBackend:
    """Chat or completions endpoints speaking the OpenAI protocol: OpenAI, vLLM, Ollama, llama.cpp,
    TGI, routers.
    """

    def __init__(self, config: BackendConfig, client: Any = None) -> None:
        preset = PRESETS.get(config.preset or "", {})
        if config.preset and not preset:
            raise ValueError(f"unknown preset {config.preset!r}; known: {', '.join(PRESETS)}")
        self.config = config
        self.base_url = config.base_url or preset.get("base_url")
        self.transport = config.transport or preset.get("transport", "chat")
        self.limit_parameter = str(
            config.options.get("limit_parameter", preset.get("limit_parameter", "max_tokens"))
        )
        self.max_top = int(
            config.options.get("max_top_logprobs", preset.get("max_top_logprobs", 20))
        )
        self.reasoning_effort = config.options.get("reasoning_effort")
        self.ntp_max_tokens = int(config.options.get("ntp_max_tokens", 1))
        self.extra_body = dict(config.options.get("extra_body") or {})
        self.drop = tuple(str(name) for name in config.options.get("drop") or ())
        unknown = sorted(set(self.drop) - set(OPTIONAL))
        if unknown:
            raise ValueError(f"drop takes only {', '.join(OPTIONAL)}; not {', '.join(unknown)}")
        self.dropped: set[str] = set(self.drop)
        self._usage = LastUsage()
        if client is None:
            from openai import OpenAI

            key_name = config.api_key_env or preset.get("api_key_env")
            key = os.environ.get(key_name, "") if key_name else ""
            client = OpenAI(
                base_url=self.base_url,
                api_key=key or "not-needed",
                max_retries=int(config.options.get("max_retries", 5)),
                timeout=float(config.options.get("timeout", 120.0)),
            )
        self.client = client

    def capabilities(self) -> Capabilities:
        """What this endpoint accepted so far."""
        return Capabilities(
            logprobs="logprobs" not in self.dropped,
            max_top_logprobs=self.max_top,
            seed="seed" not in self.dropped,
            temperature="temperature" not in self.dropped,
            transport=self.transport,
            dropped=tuple(sorted(self.dropped)),
        )

    def _call(self, **arguments: Any) -> Any:
        endpoint = (
            self.client.chat.completions if self.transport == "chat" else self.client.completions
        )
        while True:
            sent = {
                key: value
                for key, value in arguments.items()
                if key not in self.dropped and value is not None
            }
            if self.extra_body:
                sent["extra_body"] = {**self.extra_body, **(sent.get("extra_body") or {})}
            try:
                response = endpoint.create(**sent)
            except Exception as error:
                blocked = [name for name in OPTIONAL if name in sent and _unsupported(error, name)]
                if not blocked:
                    raise
                bound = _upper_bound(error) if "top_logprobs" in blocked else None
                if bound is not None and 0 < bound < int(sent["top_logprobs"]):
                    self.max_top = bound
                    arguments["top_logprobs"] = bound
                    continue
                self.dropped.update(blocked)
                if "logprobs" in blocked:
                    warnings.warn(
                        f"{self.config.model}: the endpoint rejected logprobs, so next-token "
                        f"elicitation returns no answers ({str(error)[:300]})",
                        RuntimeWarning,
                        stacklevel=2,
                    )
                continue
            usage = getattr(response, "usage", None)
            self._usage.last = (
                None
                if usage is None
                else TokenUsage(
                    input_tokens=int(getattr(usage, "prompt_tokens", 0) or 0),
                    output_tokens=int(getattr(usage, "completion_tokens", 0) or 0),
                    cache_read_input_tokens=_detail(
                        usage, "prompt_tokens_details", "cached_tokens"
                    ),
                    reasoning_tokens=_detail(
                        usage, "completion_tokens_details", "reasoning_tokens"
                    ),
                    cost=_cost(usage),
                )
            )
            return response

    def _request(self, prompt: str, **arguments: Any) -> Any:
        if self.transport == "chat":
            extra = {"reasoning_effort": self.reasoning_effort} if self.reasoning_effort else {}
            return self._call(
                model=self.config.model,
                messages=[{"role": "user", "content": prompt}],
                **extra,
                **arguments,
            )
        return self._call(model=self.config.model, prompt=prompt, **arguments)

    def _position(self, tokens: Sequence[str]) -> int | None:
        if not tokens:
            return None
        return 0 if self.ntp_max_tokens == 1 else _answer_position(tokens)

    def ntp(self, prompt: str, question: Question, *, seed: int | None) -> NtpResult:
        """Option probabilities from the top log-probabilities of the first answer token: the
        first generated token, or with `ntp_max_tokens` above 1 the first after any thinking.
        """
        self._usage.last = None
        if "logprobs" in self.dropped:
            return NtpResult(0.0, None)
        top = min(self.config.options.get("top_logprobs", 20), self.max_top)
        limit = {self.limit_parameter: self.ntp_max_tokens}
        if self.transport == "chat":
            response = self._request(
                prompt, logprobs=True, top_logprobs=top, temperature=0.0, seed=seed, **limit
            )
            if "logprobs" in self.dropped:
                return NtpResult(0.0, None)
            content = getattr(response.choices[0].logprobs, "content", None) or []
            index = self._position([str(getattr(entry, "token", "")) for entry in content])
            if index is None:
                return NtpResult(0.0, None)
            pairs = [
                (str(entry.token), float(entry.logprob)) for entry in content[index].top_logprobs
            ]
            return option_shares(pairs, question)
        response = self._request(prompt, logprobs=top, temperature=0.0, seed=seed, **limit)
        if "logprobs" in self.dropped:
            return NtpResult(0.0, None)
        logprobs = response.choices[0].logprobs
        tables = getattr(logprobs, "top_logprobs", None) or []
        tokens = getattr(logprobs, "tokens", None) or [""] * len(tables)
        index = self._position([str(token) for token in tokens[: len(tables)]])
        if index is None:
            return NtpResult(0.0, None)
        return option_shares(
            [(str(token), float(value)) for token, value in tables[index].items()], question
        )

    def full_answer(
        self, prompt: str, *, seed: int | None, temperature: float | None, max_tokens: int
    ) -> str:
        """One sampled completion."""
        limit = {self.limit_parameter: max_tokens}
        response = self._request(prompt, temperature=temperature, seed=seed, **limit)
        choice = response.choices[0]
        if self.transport == "chat":
            return str(choice.message.content or "")
        return str(choice.text or "")

    def last_usage(self) -> TokenUsage | None:
        """Tokens billed by this thread's most recent `ntp` or `full_answer` call."""
        return self._usage.last

    def count_tokens(self, text: str) -> int | None:
        """An estimated input token count via `tiktoken`, or None if it isn't installed."""
        try:
            import tiktoken
        except ImportError:
            return None
        try:
            encoding = tiktoken.encoding_for_model(self.config.model)
        except KeyError:
            encoding = tiktoken.get_encoding("o200k_base")
        return len(encoding.encode(text))

    def describe(self) -> dict[str, Any]:
        """Backend identity for the run manifest; never includes the key."""
        return {
            "kind": "openai_compatible",
            "preset": self.config.preset,
            "base_url": self.base_url,
            "model": self.config.model,
            "transport": self.transport,
            "limit_parameter": self.limit_parameter,
            "reasoning_effort": self.reasoning_effort,
            "ntp_max_tokens": self.ntp_max_tokens,
            "extra_body": self.extra_body or None,
            "drop": list(self.drop) or None,
        }
