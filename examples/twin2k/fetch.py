from __future__ import annotations

import argparse
import json
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

import popfidelity as pf

HERE = Path(__file__).resolve().parent
DATASET = "https://huggingface.co/datasets/LLM-Digital-Twin/Twin-2K-500/resolve/main"
CATALOG = "question_catalog_and_human_response_csv"
PERSONA_RUN = "LLM_simulation_results/GPT4.1-mini-simulation-llm-vs-human"
DEMOGRAPHIC_RUN = (
    "LLM_simulation_results/llm_simulations_all_specifications/"
    "Demographics Only - GPT4.1-mini/csv_comparison/csv_formatted"
)
FILES = {
    "catalog": f"{CATALOG}/question_catalog.json",
    "demographics": f"{CATALOG}/wave1_3_response.csv",
    "wave4": f"{PERSONA_RUN}/responses_wave4_formatted.csv",
    "retest": f"{PERSONA_RUN}/responses_wave1_3_formatted.csv",
    "persona": f"{PERSONA_RUN}/responses_llm_imputed_formatted.csv",
    "demographic_twin": f"{DEMOGRAPHIC_RUN}/responses_llm_imputed_formatted.csv",
}
CURLY_QUOTES = str.maketrans({chr(0x2018): "'", chr(0x2019): "'"})
SOURCES = {
    "gpt-4.1-mini-persona": "persona",
    "gpt-4.1-mini-demographics": "demographic_twin",
    "human-retest": "retest",
}
ITEM_COLUMN = "False Cons. self _{}"
QUESTION_IDS = (
    "carbon_tax",
    "clean_energy_equity",
    "clean_power_2035",
    "medicare_for_all",
    "public_option",
    "citizenship_path",
    "paid_family_leave",
    "wealth_tax",
    "more_deportations",
    "medicare_vouchers",
)
DEMOGRAPHICS = {
    "QID12": ("sex", ["Male", "Female"]),
    "QID13": ("age", ["18-29", "30-49", "50-64", "65+"]),
    "QID20": ("party", ["Republican", "Democrat", "Independent", "Something else"]),
    "QID14": (
        "education",
        [
            "Less than high school",
            "High school graduate",
            "Some college, no degree",
            "Associate's degree",
            "College graduate/some postgrad",
            "Postgraduate",
        ],
    ),
    "QID15": ("race", ["White", "Black", "Asian", "Hispanic", "Other"]),
    "QID22": (
        "ideology",
        ["Very conservative", "Conservative", "Moderate", "Liberal", "Very liberal"],
    ),
}
CELL_FAMILIES = ("sex", "age", "party")
MIN_RESPONDENTS = 20


def download(name: str, cache: Path) -> Path:
    """Downloads one file of the Twin-2K-500 dataset into the cache unless it is there already."""
    target = cache / Path(FILES[name]).name.replace(" ", "_")
    if name == "demographic_twin":
        target = cache / "demographics_only_llm_imputed_formatted.csv"
    if not target.exists():
        cache.mkdir(parents=True, exist_ok=True)
        url = f"{DATASET}/{urllib.parse.quote(FILES[name])}"
        with urllib.request.urlopen(url, timeout=120) as response:
            target.write_bytes(response.read())
    return target


def answers(path: Path) -> pd.DataFrame:
    """The ten policy items of one formatted response file, one row per twin, positions 1 to 5."""
    frame = pd.read_csv(path, skiprows=[1])
    columns = {ITEM_COLUMN.format(index + 1): name for index, name in enumerate(QUESTION_IDS)}
    chosen = frame[["TWIN_ID", *columns]].rename(columns={"TWIN_ID": "pid", **columns})
    return chosen.astype({"pid": int})


def respondents(path: Path) -> pd.DataFrame:
    """Each twin's demographics as option labels, with its cell label."""
    frame = pd.read_csv(path, usecols=["pid", *DEMOGRAPHICS])
    people = pd.DataFrame({"pid": frame["pid"].astype(int)})
    for column, (name, labels) in DEMOGRAPHICS.items():
        codes = pd.to_numeric(frame[column], errors="coerce")
        people[name] = [labels[int(code) - 1] if code == code else None for code in codes]
    people["cell_id"] = people[list(CELL_FAMILIES)].astype(str).agg("|".join, axis=1)
    return people


def questions_spec(catalog: Path) -> str:
    """The questions YAML of the ten policy items, with the catalogue's wording and scale."""
    entry = next(item for item in json.loads(catalog.read_text()) if item["QuestionID"] == "QID287")
    lines = ["schema_version: 1", "questions:"]
    for name, row in zip(QUESTION_IDS, entry["Rows"], strict=True):
        policy = row.rstrip("?").translate(CURLY_QUOTES)
        asked = f"Would you support or oppose {policy[0].lower()}{policy[1:]}? Is it {{options}}?"
        lines += [
            f"  - id: {name}",
            f"    label: {json.dumps(policy)}",
            f"    text: {json.dumps(asked)}",
            f"    options: [{', '.join(json.dumps(option) for option in entry['Columns'])}]",
        ]
    return "\n".join(lines) + "\n"


def cells(
    frame: pd.DataFrame, people: pd.DataFrame, source: str, labels: list[str]
) -> pd.DataFrame:
    """Long cells of one source: each cell's share of every option of every item."""
    joined = frame.merge(people[["pid", "cell_id"]], on="pid")
    rows = []
    for name in QUESTION_IDS:
        positions = pd.to_numeric(joined[name], errors="coerce")
        valid = joined.assign(position=positions).dropna(subset=["position"])
        for cell, block in valid.groupby("cell_id", sort=True):
            counts = np.bincount(block["position"].astype(int) - 1, minlength=len(labels))
            for option, count in zip(labels, counts, strict=True):
                rows.append(
                    {
                        "cell_id": cell,
                        "question": name,
                        "option": option,
                        "share": count / len(block),
                        "n": float(len(block)),
                        "source": source,
                    }
                )
    return pd.DataFrame(rows)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Build the Twin-2K-500 example: survey cells from the human wave-4 answers to "
        "ten policy items and model cells from the GPT-4.1-mini digital twins (CC BY 4.0)."
    )
    parser.add_argument("--cache", type=Path, default=HERE / "data" / "download")
    arguments = parser.parse_args()
    cache: Path = arguments.cache
    (HERE / "questions.yaml").write_text(
        questions_spec(download("catalog", cache)), encoding="utf-8"
    )
    questions = pf.read_questions(HERE / "questions.yaml")
    labels = list(questions[QUESTION_IDS[0]].labels)
    people = respondents(download("demographics", cache))
    sizes = people["cell_id"].value_counts()
    kept = people[people["cell_id"].isin(sizes[sizes >= MIN_RESPONDENTS].index)]
    survey = cells(answers(download("wave4", cache)), kept, "survey", labels)
    models = pd.concat(
        [
            cells(answers(download(name, cache)), kept, source, labels)
            for source, name in SOURCES.items()
        ],
        ignore_index=True,
    )
    data = HERE / "data"
    survey.drop(columns="source").to_csv(
        data / "survey_cells.csv", index=False, float_format="%.17g"
    )
    models.to_csv(data / "model_cells.csv", index=False, float_format="%.17g")
    columns = ["pid", "cell_id", *(name for name, _ in DEMOGRAPHICS.values())]
    kept[columns].to_csv(data / "respondents.csv", index=False)
    print(
        f"wrote {survey['cell_id'].nunique()} cells of {len(kept)} twins "
        f"({len(people) - len(kept)} in cells under {MIN_RESPONDENTS} left out) to {data}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
