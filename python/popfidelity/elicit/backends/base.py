from __future__ import annotations

import math
import threading
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any, Protocol

from ...questions import Question


@dataclass(frozen=True, slots=True)
class Capabilities:
    """What an endpoint supports, recorded with every run."""

    logprobs: bool
    max_top_logprobs: int
    seed: bool
    temperature: bool
    transport: str
    dropped: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class TokenUsage:
    """Tokens billed for one API call, as the provider reports them; `reasoning_tokens` are part of
    `output_tokens`, and `cost` is the provider's own figure in dollars where it reports one.
    """

    input_tokens: int
    output_tokens: int
    cache_creation_input_tokens: int = 0
    cache_read_input_tokens: int = 0
    reasoning_tokens: int = 0
    cost: float | None = None


class LastUsage(threading.local):
    """The usage of a backend's latest call, kept per thread so that concurrent workers each read
    the usage of their own call.
    """

    last: TokenUsage | None = None


@dataclass(frozen=True, slots=True)
class NtpResult:
    """Next-token probabilities of the answer options: their total mass and the renormalised
    shares.
    """

    mass: float
    shares: dict[str, float] | None
    top_token: str | None = None
    seen: dict[str, float] = field(default_factory=dict)

    @property
    def degenerate(self) -> bool:
        """True when no answer token carried probability."""
        return self.shares is None


class Backend(Protocol):
    """An endpoint that can answer prompts with option probabilities or with sampled text.

    Two methods are optional (checked with `getattr`, not part of this Protocol): `count_tokens`
    for a pre-call estimate, `last_usage` for the tokens billed by the most recent call.
    """

    def capabilities(self) -> Capabilities: ...

    def ntp(self, prompt: str, question: Question, *, seed: int | None) -> NtpResult: ...

    def full_answer(
        self, prompt: str, *, seed: int | None, temperature: float | None, max_tokens: int
    ) -> str: ...

    def describe(self) -> dict[str, Any]: ...


def option_shares(tokens: Iterable[tuple[str, float]], question: Question) -> NtpResult:
    """Sums the probabilities of tokens that spell each option's token, ignoring surrounding
    spaces.
    """
    keys = {option.token.strip(): option.label for option in question.options}
    found: dict[str, float] = {}
    seen: dict[str, float] = {}
    top: tuple[str, float] | None = None
    for token, logprob in tokens:
        probability = math.exp(logprob)
        seen[token] = seen.get(token, 0.0) + probability
        if top is None or probability > top[1]:
            top = (token, probability)
        label = keys.get(token.strip())
        if label is not None:
            found[label] = found.get(label, 0.0) + probability
    mass = math.fsum(found.values())
    if not math.isfinite(mass) or mass <= 0.0:
        return NtpResult(0.0, None, None if top is None else top[0], seen)
    shares = {option.label: found.get(option.label, 0.0) / mass for option in question.options}
    return NtpResult(mass, shares, None if top is None else top[0], seen)
