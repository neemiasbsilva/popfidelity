from __future__ import annotations

import os
from typing import Any

from ...questions import Question
from ..config import BackendConfig
from .base import Capabilities, NtpResult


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
        if getattr(response, "stop_reason", None) == "refusal":
            return ""
        return "".join(
            str(getattr(block, "text", ""))
            for block in response.content
            if getattr(block, "type", "") == "text"
        )

    def describe(self) -> dict[str, Any]:
        """Backend identity for the run manifest."""
        return {
            "kind": "anthropic",
            "model": self.config.model,
            "send_temperature": self.send_temperature,
            "max_tokens": self.max_tokens,
        }
