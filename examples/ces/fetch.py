from __future__ import annotations

import argparse
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

import popfidelity as pf
from popfidelity.aggregate import survey_cells
from popfidelity.io import write_cells

HERE = Path(__file__).resolve().parent

SOURCE = "https://dataverse.harvard.edu/api/access/datafile/14076522"

WAVE = 2024

PER_CELL = 25

SEED = 20_240_110

GENDER = {1: "Male", 2: "Female"}

RACE = {
    1: "White",
    2: "Black",
    3: "Hispanic",
    4: "Asian",
    5: "Native American",
    6: "Mixed",
    7: "Other",
    8: "Middle Eastern",
}

EDUCATION = {
    1: "No HS",
    2: "High School Graduate",
    3: "Some College",
    4: "2-Year",
    5: "4-Year",
    6: "Post-Grad",
}

IDEOLOGY = {
    "Very Liberal": "Very liberal",
    "Liberal": "Liberal",
    "Moderate": "Moderate",
    "Conservative": "Conservative",
    "Very Conservative": "Very conservative",
}

CHURCH = {
    1: "More than once a week",
    2: "Once a week",
    3: "Once or twice a month",
    4: "A few times a year",
    5: "Seldom",
    6: "Never",
}

ECONOMY = {
    1: "Gotten much better",
    2: "Gotten somewhat better",
    3: "Stayed about the same",
    4: "Gotten somewhat worse",
    5: "Gotten much worse",
}

STATES = {
    "AL": "Alabama",
    "AK": "Alaska",
    "AZ": "Arizona",
    "AR": "Arkansas",
    "CA": "California",
    "CO": "Colorado",
    "CT": "Connecticut",
    "DE": "Delaware",
    "DC": "District of Columbia",
    "FL": "Florida",
    "GA": "Georgia",
    "HI": "Hawaii",
    "ID": "Idaho",
    "IL": "Illinois",
    "IN": "Indiana",
    "IA": "Iowa",
    "KS": "Kansas",
    "KY": "Kentucky",
    "LA": "Louisiana",
    "ME": "Maine",
    "MD": "Maryland",
    "MA": "Massachusetts",
    "MI": "Michigan",
    "MN": "Minnesota",
    "MS": "Mississippi",
    "MO": "Missouri",
    "MT": "Montana",
    "NE": "Nebraska",
    "NV": "Nevada",
    "NH": "New Hampshire",
    "NJ": "New Jersey",
    "NM": "New Mexico",
    "NY": "New York",
    "NC": "North Carolina",
    "ND": "North Dakota",
    "OH": "Ohio",
    "OK": "Oklahoma",
    "OR": "Oregon",
    "PA": "Pennsylvania",
    "RI": "Rhode Island",
    "SC": "South Carolina",
    "SD": "South Dakota",
    "TN": "Tennessee",
    "TX": "Texas",
    "UT": "Utah",
    "VT": "Vermont",
    "VA": "Virginia",
    "WA": "Washington",
    "WV": "West Virginia",
    "WI": "Wisconsin",
    "WY": "Wyoming",
}


def age_band(age: float) -> str:
    if age < 30:
        return "18-29"
    if age < 45:
        return "30-44"
    if age < 65:
        return "45-64"
    return "65+"


def race_group(race: str) -> str:
    return race if race in {"White", "Black", "Hispanic"} else "Other"


def education_group(education: str) -> str:
    if education in {"No HS", "High School Graduate"}:
        return "High school or less"
    if education in {"Some College", "2-Year"}:
        return "Some college"
    return "College degree"


def respondents(source: Path) -> pd.DataFrame:
    frame = pd.read_feather(source)
    wave = frame[frame["year"].eq(WAVE) & frame["gender"].isin(GENDER)].copy()
    wave["respondent_id"] = wave["case_id"].astype("int64").astype(str)
    wave["gender"] = wave["gender"].astype(int).map(GENDER)
    wave["race"] = wave["race"].astype(int).map(RACE)
    wave["educ"] = wave["educ"].astype(int).map(EDUCATION)
    wave["state"] = wave["st"].astype(str).map(STATES)
    wave["ideo5"] = wave["ideo5"].astype(str).map(IDEOLOGY)
    wave["relig_church"] = wave["relig_church"].map(CHURCH)
    wave["economy_retro"] = wave["economy_retro"].map(ECONOMY)
    wave["cell_id"] = (
        wave["gender"]
        + "|"
        + wave["age"].map(age_band)
        + "|"
        + wave["race"].map(race_group)
        + "|"
        + wave["educ"].map(education_group)
    )
    columns = [
        "respondent_id",
        "cell_id",
        "year",
        "state",
        "age",
        "gender",
        "race",
        "educ",
        "weight",
        "ideo5",
        "relig_church",
        "economy_retro",
    ]
    return wave[columns].dropna(subset=["cell_id", "state", "educ", "race"]).reset_index(drop=True)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build the CES 2024 example from the CC0 cumulative file."
    )
    parser.add_argument(
        "--source", type=Path, default=HERE / "data" / "cumulative_2006-2025.feather"
    )
    parser.add_argument("--per-cell", type=int, default=PER_CELL)
    arguments = parser.parse_args()
    if not arguments.source.exists():
        arguments.source.parent.mkdir(parents=True, exist_ok=True)
        print(f"downloading the CES cumulative file (144 MB, CC0) to {arguments.source}")
        urllib.request.urlretrieve(SOURCE, arguments.source)
    people = respondents(arguments.source)
    questions = pf.read_questions(HERE / "questions.yaml")
    cells = [survey_cells(people, question, weight="weight") for question in questions.values()]
    write_cells(cells, HERE / "data" / "survey_cells.csv", source="survey")
    sample = (
        people.sample(frac=1.0, random_state=SEED)
        .groupby("cell_id", sort=False)
        .head(arguments.per_cell)
        .sort_values(["cell_id", "respondent_id"])
    )
    sample.to_csv(HERE / "data" / "respondents_sample.csv", index=False)
    print(
        f"{len(people)} respondents in {people['cell_id'].nunique()} cells; "
        f"sampled {len(sample)} for elicitation"
    )


if __name__ == "__main__":
    np.seterr(all="ignore")
    main()
