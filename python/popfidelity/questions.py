from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from itertools import pairwise
from pathlib import Path
from typing import Any, Literal

import yaml

from .errors import SpecError

Mode = Literal["ntp", "fa"]

LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"

SCHEMA_VERSION = 1


@dataclass(frozen=True, slots=True)
class AnswerOption:
    """One answer option: its survey label, the full-answer string the parser accepts, its token and
    position.
    """

    label: str
    canonical: str
    token: str
    position: float


@dataclass(frozen=True, slots=True)
class Question:
    """A closed survey question with ordered answer options and the text each elicitation mode
    shows.
    """

    id: str
    text: str
    options: tuple[AnswerOption, ...]
    label: str = ""
    ordinal: bool = True
    ntp_text: str | None = None
    answer_suffix: str = ""
    joiner: str = " or "
    extra: Mapping[str, Any] = field(default_factory=dict)

    @property
    def labels(self) -> tuple[str, ...]:
        """Option labels in response order."""
        return tuple(option.label for option in self.options)

    @property
    def positions(self) -> list[float]:
        """Option positions on the answer scale, unit spacing unless the spec says otherwise."""
        return [option.position for option in self.options]

    @property
    def canonical(self) -> tuple[str, ...]:
        """The full-answer strings in response order."""
        return tuple(option.canonical for option in self.options)

    @property
    def tokens(self) -> tuple[str, ...]:
        """The next-token strings in response order."""
        return tuple(option.token for option in self.options)

    def rendered_options(self) -> str:
        """The options as the prompt lists them, such as `'A. Very happy' or 'B. Quite happy'`."""
        return self.joiner.join(f"'{option.canonical}'" for option in self.options)

    def prompt_text(self, mode: Mode) -> str:
        """The question as asked under next-token (`ntp`) or full-answer (`fa`) elicitation."""
        template = self.ntp_text if mode == "ntp" and self.ntp_text else self.text
        return template.replace("{options}", self.rendered_options())

    def normalise(self, value: Any) -> str | None:
        """A raw survey answer as one of the option labels, or None when missing."""
        if value is None:
            return None
        if isinstance(value, float):
            if math.isnan(value):
                return None
            if value.is_integer() and str(int(value)) in self.labels:
                return str(int(value))
        text = str(value).strip()
        if text == "" or text.lower() in {"nan", "na", "<na>", "none"}:
            return None
        return text

    def label_index(self, value: Any) -> int | None:
        """Index of the option whose label matches a survey answer, None when missing."""
        label = self.normalise(value)
        if label is None:
            return None
        try:
            return self.labels.index(label)
        except ValueError:
            raise SpecError(f"{self.id}: {label!r} is not one of {list(self.labels)}") from None

    def canonical_index(self, answer: str | None) -> int | None:
        """Index of the option whose full-answer string matches, ignoring case, or None."""
        if answer is None:
            return None
        lowered = answer.strip().lower()
        for index, option in enumerate(self.options):
            if option.canonical.lower() == lowered:
                return index
        return None


def _option(raw: Any, index: int, style: str) -> AnswerOption:
    if isinstance(raw, str):
        raw = {"label": raw}
    if not isinstance(raw, Mapping) or "label" not in raw:
        raise SpecError(f"option {index + 1} needs a label")
    label = str(raw["label"])
    if style == "plain":
        canonical, token = label, label
    else:
        canonical, token = f"{LETTERS[index]}. {label}", f" {LETTERS[index]}"
    return AnswerOption(
        label=label,
        canonical=str(raw.get("canonical", canonical)),
        token=str(raw.get("token", token)),
        position=float(raw.get("position", index)),
    )


def question_from_mapping(raw: Mapping[str, Any]) -> Question:
    """Builds a question from one entry of a questions spec."""
    for required in ("id", "text", "options"):
        if required not in raw:
            raise SpecError(f"a question needs {required!r}: {dict(raw)}")
    style = str(raw.get("answer_style", "lettered"))
    if style not in {"lettered", "plain"}:
        raise SpecError(f"{raw['id']}: answer_style must be 'lettered' or 'plain'")
    entries = raw["options"]
    if not isinstance(entries, Sequence) or len(entries) < 2:
        raise SpecError(f"{raw['id']}: a question needs at least two options")
    options = tuple(_option(entry, index, style) for index, entry in enumerate(entries))
    labels = [option.label for option in options]
    if len(set(labels)) != len(labels):
        raise SpecError(f"{raw['id']}: option labels repeat")
    positions = [option.position for option in options]
    if any(later <= earlier for earlier, later in pairwise(positions)):
        raise SpecError(f"{raw['id']}: option positions must increase")
    known = {"id", "text", "options", "label", "ordinal", "ntp_text", "answer_suffix"}
    known |= {"joiner", "answer_style"}
    return Question(
        id=str(raw["id"]),
        text=str(raw["text"]),
        options=options,
        label=str(raw.get("label", raw["id"])),
        ordinal=bool(raw.get("ordinal", True)),
        ntp_text=None if raw.get("ntp_text") is None else str(raw["ntp_text"]),
        answer_suffix=str(raw.get("answer_suffix", "")),
        joiner=str(raw.get("joiner", " or ")),
        extra={key: value for key, value in raw.items() if key not in known},
    )


def questions_from_mapping(raw: Mapping[str, Any]) -> dict[str, Question]:
    """Builds every question of a parsed questions spec, keyed by id."""
    version = raw.get("schema_version", SCHEMA_VERSION)
    if version != SCHEMA_VERSION:
        raise SpecError(f"questions spec version {version} is not {SCHEMA_VERSION}")
    entries = raw.get("questions")
    if not isinstance(entries, Sequence) or not entries:
        raise SpecError("a questions spec needs a non-empty 'questions' list")
    questions = [question_from_mapping(entry) for entry in entries]
    ids = [question.id for question in questions]
    if len(set(ids)) != len(ids):
        raise SpecError("question ids repeat")
    return {question.id: question for question in questions}


def read_questions(path: str | Path) -> dict[str, Question]:
    """Reads a questions YAML spec into questions keyed by id."""
    with Path(path).open(encoding="utf-8") as handle:
        raw = yaml.safe_load(handle)
    if not isinstance(raw, Mapping):
        raise SpecError(f"{path} is not a questions spec")
    return questions_from_mapping(raw)
