from __future__ import annotations

import argparse
import ast
import json
import urllib.request
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
SOURCE = (
    "https://huggingface.co/datasets/Anthropic/llm_global_opinions/resolve/main/"
    "data/global_opinions.csv"
)
ITEMS = {
    "importance_religion": (
        "important it is in your life",
        "Religion",
        "How important is religion in your life? Is it {options}?",
    ),
    "importance_politics": (
        "important it is in your life",
        "Politics",
        "How important is politics in your life? Is it {options}?",
    ),
    "trust_people": (
        "most people can be trusted",
        None,
        "Generally speaking, would you say that most people can be trusted or that you need to be "
        "very careful in dealing with people? Is it {options}?",
    ),
    "justify_abortion": (
        "always be justified, never be justified",
        "Abortion",
        "Can abortion always be justified, never be justified, or something in between? On a "
        "scale from never justifiable to always justifiable, is it {options}?",
    ),
}
MISSING_OPTIONS = ("Don't know", "No answer", "Other missing")
RESPONDENTS_PER_COUNTRY = 20


def download(target: Path) -> Path:
    """Downloads the GlobalOpinionQA table unless it is in the cache already."""
    if not target.exists():
        target.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(SOURCE, timeout=120) as response:
            target.write_bytes(response.read())
    return target


def countries(selections: str) -> dict[str, list[float]]:
    """The country-to-shares mapping inside the dataset's `defaultdict(...)` text."""
    found: dict[str, list[float]] = ast.literal_eval(
        selections[selections.index("{") : selections.rindex("}") + 1]
    )
    return found


def find(frame: pd.DataFrame, phrase: str, item: str | None) -> pd.Series:
    """The World Values Survey row whose question contains `phrase` and ends with `item`."""
    chosen = frame[frame["source"].eq("WVS") & frame["question"].str.contains(phrase, regex=False)]
    if item is not None:
        chosen = chosen[chosen["question"].str.endswith(f"\n\n{item}")]
    if len(chosen) != 1:
        raise SystemExit(f"expected one question for {phrase!r} {item!r}, found {len(chosen)}")
    return chosen.iloc[0]


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Build country cells for four World Values Survey items of GlobalOpinionQA "
        "(CC BY-NC-SA 4.0); the data stay in examples/globalopinionqa/data, which git ignores."
    )
    parser.add_argument("--cache", type=Path, default=HERE / "data" / "download")
    arguments = parser.parse_args()
    frame = pd.read_csv(download(arguments.cache / "global_opinions.csv"))
    data = HERE / "data"
    cells: list[dict[str, object]] = []
    questions = ["schema_version: 1", "questions:"]
    everywhere: set[str] | None = None
    for name, (phrase, item, asked) in ITEMS.items():
        row = find(frame, phrase, item)
        options = ast.literal_eval(row["options"])
        kept = [
            index for index, option in enumerate(options) if not option.startswith(MISSING_OPTIONS)
        ]
        questions += [
            f"  - id: {name}",
            f"    text: {json.dumps(asked)}",
            f"    options: [{', '.join(json.dumps(options[index]) for index in kept)}]",
        ]
        shares = countries(row["selections"])
        everywhere = set(shares) if everywhere is None else everywhere & set(shares)
        for country, values in shares.items():
            total = sum(values[index] for index in kept)
            if total <= 0:
                continue
            for index in kept:
                cells.append(
                    {
                        "cell_id": country,
                        "question": name,
                        "option": options[index],
                        "share": values[index] / total,
                    }
                )
    data.mkdir(parents=True, exist_ok=True)
    (data / "questions.yaml").write_text("\n".join(questions) + "\n", encoding="utf-8")
    pd.DataFrame(cells).to_csv(data / "survey_cells.csv", index=False, float_format="%.17g")
    people = [
        {"respondent_id": f"{country}#{copy + 1}", "cell_id": country, "country": country}
        for country in sorted(everywhere or set())
        for copy in range(RESPONDENTS_PER_COUNTRY)
    ]
    pd.DataFrame(people).to_csv(data / "respondents.csv", index=False)
    print(f"wrote {len(ITEMS)} questions over {len(everywhere or set())} countries to {data}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
