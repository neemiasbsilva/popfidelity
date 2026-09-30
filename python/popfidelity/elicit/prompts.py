from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import pandas as pd

from ..questions import Mode, Question


@dataclass(frozen=True, slots=True)
class ContextItem:
    """One interview line placed before the target question: a respondent column, its question and
    answer wording.
    """

    column: str
    question: str
    answers: Mapping[str, str] = field(default_factory=dict)

    def answer(self, value: Any) -> str | None:
        """The rendered answer for a respondent's value, or None to leave the line out."""
        if value is None or (isinstance(value, float) and math.isnan(value)):
            return None
        if isinstance(value, float) and value.is_integer():
            value = int(value)
        text = str(value).strip()
        if text == "" or text in {"nan", "NA", "<NA>"}:
            return None
        return self.answers.get(text, text)


@dataclass(frozen=True, slots=True)
class PromptRecord:
    """One prompt to send: its id (respondent for full answers, profile for next-token), profile and
    text.
    """

    prompt_id: str
    profile_id: str
    mode: Mode
    question: str
    text: str


def build_prompt(
    row: Mapping[Any, Any], context: Sequence[ContextItem], question: Question, mode: Mode
) -> str:
    """The interview prompt of Argyle et al. and Boelaert et al.: `Question:`/`Answer:` pairs, then
    the target.
    """
    lines: list[str] = []
    for item in context:
        answer = item.answer(row.get(item.column))
        if answer is None:
            continue
        lines.extend((f"Question: {item.question}", f"Answer: {answer}"))
    lines.append(f"Question: {question.prompt_text(mode)}")
    return "\n".join(lines) + f"\nAnswer:{question.answer_suffix}".rstrip("\n")


def profile_id(row: Mapping[Any, Any], context: Sequence[ContextItem]) -> str:
    """A stable id of the rendered context: respondents who would see the same prompt share it."""
    rendered = {item.column: item.answer(row.get(item.column)) for item in context}
    payload = json.dumps(rendered, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def profile_ids(respondents: pd.DataFrame, context: Sequence[ContextItem]) -> pd.Series:
    """Every respondent's profile id."""
    return pd.Series(
        [profile_id(row, context) for row in respondents.to_dict("records")],
        index=respondents.index,
        name="profile_id",
    )


def prompt_records(
    respondents: pd.DataFrame,
    context: Sequence[ContextItem],
    question: Question,
    mode: Mode,
    *,
    respondent: str = "respondent_id",
) -> list[PromptRecord]:
    """One full-answer prompt per respondent, or one next-token prompt per distinct profile."""
    records: list[PromptRecord] = []
    seen: set[str] = set()
    for row in respondents.to_dict("records"):
        profile = profile_id(row, context)
        if mode == "ntp":
            if profile in seen:
                continue
            seen.add(profile)
            prompt = profile
        else:
            prompt = str(row[respondent])
        records.append(
            PromptRecord(
                prompt_id=prompt,
                profile_id=profile,
                mode=mode,
                question=question.id,
                text=build_prompt(row, context, question, mode),
            )
        )
    return records
