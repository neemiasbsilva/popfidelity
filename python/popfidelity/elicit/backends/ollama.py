from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from typing import Any

from ...questions import Question
from ..config import BackendConfig
from .base import Capabilities, NtpResult, option_shares

DEFAULT_URL = "http://localhost:11434"

RETRYABLE = (urllib.error.URLError, TimeoutError, ConnectionError)


class OllamaBackend:
    """Ollama's native generate API, raw by default so the interview prompt reaches the model
    untemplated.
    """

    def __init__(self, config: BackendConfig) -> None:
        self.config = config
        url = (config.base_url or DEFAULT_URL).rstrip("/")
        self.url = url.removesuffix("/v1")
        self.raw = bool(config.options.get("raw", True))
        self.think = config.options.get("think", False)
        self.keep_alive = config.options.get("keep_alive", "5m")
        self.timeout = float(config.options.get("timeout", 120.0))
        self.attempts = int(config.options.get("max_retries", 5)) + 1

    def capabilities(self) -> Capabilities:
        """Top-20 log-probabilities, seeded sampling and temperature."""
        return Capabilities(
            logprobs=True,
            max_top_logprobs=20,
            seed=True,
            temperature=True,
            transport="ollama-generate",
        )

    def _generate(self, prompt: str, options: dict[str, Any], **extra: Any) -> dict[str, Any]:
        body = {
            "model": self.config.model,
            "prompt": prompt,
            "raw": self.raw,
            "stream": False,
            "keep_alive": self.keep_alive,
            "options": {key: value for key, value in options.items() if value is not None},
            **extra,
        }
        if not self.raw and self.think is not None:
            body["think"] = self.think
        request = urllib.request.Request(
            f"{self.url}/api/generate",
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        for attempt in range(self.attempts):
            try:
                with urllib.request.urlopen(request, timeout=self.timeout) as response:
                    payload: dict[str, Any] = json.loads(response.read().decode("utf-8"))
                    return payload
            except urllib.error.HTTPError:
                raise
            except RETRYABLE:
                if attempt == self.attempts - 1:
                    raise
                time.sleep(min(30.0, 2.0**attempt))
        raise RuntimeError("unreachable")

    def ntp(self, prompt: str, question: Question, *, seed: int | None) -> NtpResult:
        """Option probabilities from the top-20 log-probabilities of the first generated token."""
        top = min(int(self.config.options.get("top_logprobs", 20)), 20)
        payload = self._generate(
            prompt,
            {"num_predict": 1, "temperature": 0, "seed": seed},
            logprobs=True,
            top_logprobs=top,
        )
        entries = payload.get("logprobs") or []
        if not entries:
            return NtpResult(0.0, None)
        pairs = [
            (str(item["token"]), float(item["logprob"])) for item in entries[0]["top_logprobs"]
        ]
        return option_shares(pairs, question)

    def full_answer(
        self, prompt: str, *, seed: int | None, temperature: float | None, max_tokens: int
    ) -> str:
        """One sampled completion."""
        payload = self._generate(
            prompt, {"num_predict": max_tokens, "temperature": temperature, "seed": seed}
        )
        return str(payload.get("response", ""))

    def describe(self) -> dict[str, Any]:
        """Backend identity for the run manifest."""
        return {"kind": "ollama", "url": self.url, "model": self.config.model, "raw": self.raw}
