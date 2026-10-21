from __future__ import annotations

import os
from typing import Any

from ...questions import Question
from ..config import BackendConfig
from .base import Capabilities, LastUsage, NtpResult, TokenUsage


class AnthropicBackend:
    """Claude through the Messages API: full answers only, since the API returns no log-
    probabilities.
    """

    def __init__(self, config: BackendConfig, client: Any = None) -> None:
        self.config = config
        self.send_temperature = bool(config.options.get("send_temperature", False))
        self.max_tokens = int(config.options.get("max_tokens", 1024))
        if client is None:
            from anthropic import Anthropic

            key_name = config.api_key_env or "ANTHROPIC_API_KEY"
            client = Anthropic(
                api_key=os.environ.get(key_name) or None,
                max_retries=int(config.options.get("max_retries", 5)),
            )
        self.client = client
        self._usage = LastUsage()

    def capabilities(self) -> Capabilities:
        """No log-probabilities and no seed; temperature only where the model accepts it."""
        return Capabilities(
            logprobs=False,
            max_top_logprobs=0,
            seed=False,
            temperature=self.send_temperature,
            transport="messages",
        )

    def ntp(self, prompt: str, question: Question, *, seed: int | None) -> NtpResult:
        """Always degenerate: the runner then elicits full answers only."""
        self._usage.last = None
        return NtpResult(0.0, None)

    def full_answer(
        self, prompt: str, *, seed: int | None, temperature: float | None, max_tokens: int
    ) -> str:
        """One sampled reply; `max_tokens` is raised to leave room for adaptive thinking."""
        extra: dict[str, Any] = {}
        if self.send_temperature and temperature is not None:
            extra["temperature"] = temperature
        response = self.client.messages.create(
            model=self.config.model,
            max_tokens=max(max_tokens, self.max_tokens),
            messages=[{"role": "user", "content": prompt}],
            extra_body=extra or None,
        )
        usage = getattr(response, "usage", None)
        self._usage.last = (
            None
            if usage is None
            else TokenUsage(
                input_tokens=int(getattr(usage, "input_tokens", 0) or 0),
                output_tokens=int(getattr(usage, "output_tokens", 0) or 0),
                cache_creation_input_tokens=int(
                    getattr(usage, "cache_creation_input_tokens", 0) or 0
                ),
                cache_read_input_tokens=int(getattr(usage, "cache_read_input_tokens", 0) or 0),
            )
        )
        if getattr(response, "stop_reason", None) == "refusal":
            return ""
        return "".join(
            str(getattr(block, "text", ""))
            for block in response.content
            if getattr(block, "type", "") == "text"
        )

    def last_usage(self) -> TokenUsage | None:
        """Tokens billed by this thread's most recent `full_answer` call."""
        return self._usage.last

    def count_tokens(self, text: str) -> int | None:
        """Exact input token count for a prompt, via the Messages token-counting endpoint."""
        response = self.client.messages.count_tokens(
            model=self.config.model, messages=[{"role": "user", "content": text}]
        )
        return int(response.input_tokens)

    def describe(self) -> dict[str, Any]:
        """Backend identity for the run manifest."""
        return {
            "kind": "anthropic",
            "model": self.config.model,
            "send_temperature": self.send_temperature,
            "max_tokens": self.max_tokens,
        }
