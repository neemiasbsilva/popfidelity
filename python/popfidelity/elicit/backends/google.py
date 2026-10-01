from __future__ import annotations

import os
from typing import Any

from ...questions import Question
from ..config import BackendConfig
from .base import Capabilities, NtpResult


class GoogleBackend:
    """Gemini through the google-genai SDK: full answers only, since Gemini 3 returns no log-
    probabilities.
    """

    def __init__(self, config: BackendConfig, client: Any = None) -> None:
        self.config = config
        if client is None:
            from google import genai

            key_name = config.api_key_env or "GEMINI_API_KEY"
            client = genai.Client(api_key=os.environ.get(key_name) or None)
        self.client = client

    def capabilities(self) -> Capabilities:
        """Seeded sampling at a chosen temperature, no log-probabilities."""
        return Capabilities(
            logprobs=False,
            max_top_logprobs=0,
            seed=True,
            temperature=True,
            transport="generate_content",
        )

    def ntp(self, prompt: str, question: Question, *, seed: int | None) -> NtpResult:
        """Always degenerate: the runner then elicits full answers only."""
        return NtpResult(0.0, None)

    def full_answer(
        self, prompt: str, *, seed: int | None, temperature: float | None, max_tokens: int
    ) -> str:
        """One sampled reply."""
        from google.genai import types

        response = self.client.models.generate_content(
            model=self.config.model,
            contents=prompt,
            config=types.GenerateContentConfig(
                temperature=temperature,
                max_output_tokens=max(max_tokens, int(self.config.options.get("max_tokens", 256))),
                seed=seed,
            ),
        )
        return str(response.text or "")

    def describe(self) -> dict[str, Any]:
        """Backend identity for the run manifest."""
        return {"kind": "google", "model": self.config.model}
