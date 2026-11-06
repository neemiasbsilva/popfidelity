from __future__ import annotations

import hashlib
import re

from ..questions import Question

THINKING = re.compile(r"<think>.*?</think>", flags=re.DOTALL | re.IGNORECASE)

UNCLOSED = re.compile(r"<think>.*$", flags=re.DOTALL | re.IGNORECASE)

DECORATION = " \t\"'*`_"

LABEL = re.compile(r"^\s*answer\s*[:\-]\s*", re.IGNORECASE)

LEADING_NUMBER = re.compile(r"^\d+")


def strip_reasoning(text: str) -> str:
    """The text with `<think>` blocks removed; an unclosed block removes everything after it."""
    return UNCLOSED.sub("", THINKING.sub("", text))


def _first_line(text: str) -> str:
    return re.sub(r"\n+.*$", "", text, flags=re.DOTALL).strip()


def _letters_for_digits(line: str, question: Question) -> str:
    if question.canonical == question.labels:
        return line
    found = LEADING_NUMBER.match(line)
    if found is None or not 1 <= int(found[0]) <= len(question.options):
        return line
    return question.options[int(found[0]) - 1].token.strip() + line[found.end() :]


def _strict(line: str, question: Question) -> str | None:
    line = LABEL.sub("", line)
    line = _letters_for_digits(line, question)
    for expected in question.canonical:
        if line.casefold() == expected.casefold():
            return expected
    return None


def parse_full_answer(text: str, question: Question, *, lenient: bool = False) -> str | None:
    """The canonical answer a completion gives: its first line matched case-insensitively, as the
    paper parses.
    """
    cleaned = strip_reasoning(text)
    found = _strict(_first_line(cleaned), question)
    if found is not None or not lenient:
        return found
    for line in cleaned.splitlines():
        candidate = LABEL.sub("", line.strip()).strip(DECORATION).rstrip(".").strip()
        if not candidate:
            continue
        found = _strict(candidate, question)
        if found is not None:
            return found
        for option in question.options:
            letter = option.canonical.split(".", 1)[0]
            if candidate.casefold() in {option.label.casefold(), letter.casefold()}:
                return option.canonical
        return None
    return None


def stable_seed(identifier: str, seed: int) -> int:
    """A 31-bit seed derived from an identifier and a run seed by SHA-256, never zero."""
    payload = f"{seed}\0{identifier}".encode()
    value = int.from_bytes(hashlib.sha256(payload).digest()[:4], "big") & 0x7FFFFFFF
    return value or 1


def replicate_seed(seed: int, replicate: int) -> int:
    """The seed of replicate `replicate` (counted from one) of a run seeded with `seed`."""
    if replicate < 1:
        raise ValueError("replicates count from one")
    return seed + replicate - 1


def attempt_seed(prompt_id: str, attempt: int, seed: int) -> int:
    """The seed of one full-answer attempt, so a rerun redraws exactly the same answers."""
    return stable_seed(f"{prompt_id}#{attempt}", seed)


def sha256_text(text: str) -> str:
    """Hex SHA-256 of a text, as stored with every prompt."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()
