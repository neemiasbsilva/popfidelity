from __future__ import annotations

import argparse
import os
import sys
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

import popfidelity as pf
from popfidelity.aggregate import fa_cells, ntp_cells, retain, survey_cells

ROOT = Path(__file__).resolve().parents[1]

SPECS = ROOT / "examples" / "machine-bias"

PAPER_COLUMNS = {
    "d_survey": "d_wvs",
    "d_model": "d_llm",
    "score_adaptability": "score_dispersion",
    "binding_component": "binding_term",
}

EVERY_CELL = "every retained cell"

UPSTREAM = Path("upstream") / "extracted" / "Machine-Bias-replication" / "data"

ARCHIVED_MODEL = "Mixtral-8x7B"

COMPARED = (
    "n_cells",
    "n_pairs",
    "e_mean_nemd",
    "e_q10_nemd",
    "e_q25_nemd",
    "e_median_nemd",
    "e_q75_nemd",
    "e_q90_nemd",
    "d_wvs",
    "d_llm",
    "adaptability_ratio",
    "rho_structure",
    "rho_orientation",
    "model_flat",
    "c_center_nemd",
    "score_accuracy",
    "score_dispersion",
    "score_structure",
    "score_center",
    "pfs",
    "pfs_with_center",
    "binding_term",
)

PAIRED_COMPARED = (
    *COMPARED,
    *(f"base_{name}" for name in ("e_mean_nemd", "d_llm", "adaptability_ratio", "rho_structure")),
    *(f"base_{name}" for name in ("rho_orientation", "c_center_nemd", "score_accuracy")),
    "base_score_dispersion",
    *(f"base_{name}" for name in ("score_structure", "score_center", "pfs", "pfs_with_center")),
    "base_model_flat",
    "base_binding_term",
)


@dataclass(frozen=True)
class Run:
    source: str
    question: str
    ntp: Path | None
    fa: Path | None
    ntp_columns: tuple[str, ...]


def usage() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Recompute the Population Fidelity paper's tables with popfidelity and compare."
    )
    parser.add_argument(
        "--paper",
        type=Path,
        default=Path(
            os.environ.get(
                "POPFIDELITY_PAPER_REPOSITORY", ROOT.parent / "TowardsSociallyGroundedAISafety"
            )
        ),
    )
    parser.add_argument("--tolerance", type=float, default=1e-12)
    parser.add_argument("--questions", nargs="*", default=None)
    parser.add_argument("--sources", nargs="*", default=None)
    parser.add_argument("--skip-paired", action="store_true")
    return parser


def run_files(paper: Path, source: str, question: pf.Question) -> Run:
    if source == "archived":
        folder = paper / UPSTREAM / "LLM-outputs" / "csv"
        ntp = folder / f"NTP-{ARCHIVED_MODEL}-{question.id}.csv"
        fa = folder / f"FA-{ARCHIVED_MODEL}.csv"
    elif source == "fresh":
        folder = paper / "outputs" / "fresh" / question.id
        ntp = folder / f"NTP-{ARCHIVED_MODEL}-{question.id}.csv"
        fa = folder / f"FA-{ARCHIVED_MODEL}-{question.id}.csv"
    else:
        parts = source.split("/")
        model, arm = parts[1], parts[2]
        folder = paper / "outputs" / source / question.id
        ntp = folder / f"NTP-{model}-{arm}-{question.id}.csv"
        fa = folder / f"FA-{model}-{arm}-{question.id}.csv"
    columns = tuple(f"X{index}" for index in range(10)) if question.id == "d_polpos" else ()
    return Run(
        source=source,
        question=question.id,
        ntp=ntp if ntp.exists() else None,
        fa=fa if fa.exists() else None,
        ntp_columns=columns,
    )


def respondents(paper: Path) -> pd.DataFrame:
    data = paper / UPSTREAM
    survey = pd.read_csv(data / "WVS" / "wvs-data.csv")
    cells = pd.read_csv(data / "subpops.csv")
    if not survey["id"].equals(cells["id"]):
        raise SystemExit("WVS and subpopulation rows are not aligned")
    return survey.assign(cell_id=cells["subpop"].astype(str), profile_id=survey["profile"])


def model_cells(run: Run, people: pd.DataFrame, question: pf.Question) -> dict[str, pf.Cells]:
    found: dict[str, pf.Cells] = {}
    if run.ntp is not None:
        profiles = pd.read_csv(run.ntp)
        columns = [name for name in run.ntp_columns if name in profiles.columns]
        if not columns:
            columns = [chr(ord("A") + index) for index in range(len(question.options))]
        found["ntp"] = ntp_cells(
            profiles.rename(columns={"profile": "profile_id"}),
            people,
            question,
            columns=columns,
        )
    if run.fa is not None:
        answers = pd.read_csv(run.fa)[["id", question.id]]
        found["fa"] = fa_cells(
            answers.rename(columns={"id": "respondent_id", question.id: "answer"}),
            people.rename(columns={"id": "respondent_id"}),
            question,
        )
    return found


def to_paper(frame: pd.DataFrame) -> pd.DataFrame:
    renamed = frame.rename(
        columns={
            **PAPER_COLUMNS,
            **{f"base_{key}": f"base_{value}" for key, value in PAPER_COLUMNS.items()},
        }
    )
    renamed["level"] = renamed["level"].replace({pf.pfs.EVERY_CELL: EVERY_CELL})
    return renamed


def differences(
    found: pd.DataFrame, expected: pd.DataFrame, columns: tuple[str, ...]
) -> Iterator[tuple[str, float]]:
    for column in columns:
        left = found[column]
        right = expected[column]
        if column.endswith("binding_term") or column.endswith("model_flat"):
            left_values = left.astype(object).where(left.notna(), None).tolist()
            right_values = right.astype(object).where(right.notna(), None).tolist()
            mismatched = sum(a != b for a, b in zip(left_values, right_values, strict=True))
            yield column, float(mismatched)
            continue
        a = left.to_numpy(dtype=np.float64)
        b = right.to_numpy(dtype=np.float64)
        same_nan = np.isnan(a) == np.isnan(b)
        if not same_nan.all():
            yield column, float("inf")
            continue
        finite = ~np.isnan(a)
        yield column, float(np.abs(a[finite] - b[finite]).max()) if finite.any() else 0.0


def main() -> int:
    arguments = usage().parse_args()
    paper: Path = arguments.paper
    groups_table = paper / "outputs" / "culture" / "population_fidelity_groups.csv"
    if not groups_table.exists() or not (paper / UPSTREAM / "WVS" / "wvs-data.csv").exists():
        print(f"skipped: the paper repository with its upstream data is not at {paper}")
        return 0
    questions = pf.read_questions(SPECS / "questions.yaml")
    spec = pf.read_facets(SPECS / "facets.yaml")
    expected_groups = pd.read_csv(groups_table)
    expected_paired = pd.read_csv(paper / "outputs" / "culture" / "population_fidelity_paired.csv")
    people = respondents(paper)
    facets = spec.from_labels(people["cell_id"].unique())
    worst: dict[str, float] = {}
    compared_rows = 0
    sources = arguments.sources or sorted(expected_groups["source"].unique())
    selected = arguments.questions or sorted(expected_groups["question"].unique())
    retained: dict[tuple[str, str], dict[str, pf.Cells]] = {}
    survey_by_question: dict[str, pf.Cells] = {}
    for name in selected:
        question = questions[name]
        survey = survey_cells(people, question)
        survey_by_question[name] = survey
        for source in sources:
            block = expected_groups[
                expected_groups["source"].eq(source) & expected_groups["question"].eq(name)
            ]
            if block.empty:
                continue
            run = run_files(paper, source, question)
            models = model_cells(run, people, question)
            kept_survey, kept = retain(survey, models)
            retained[(name, source)] = kept
            for mode, model in kept.items():
                expected = block[block["mode"].eq(mode)]
                if expected.empty:
                    continue
                found = to_paper(pf.score_groups(kept_survey, model, facets))
                merged = found.merge(
                    expected, on=["group", "level"], suffixes=("", "_paper"), validate="one_to_one"
                )
                if len(merged) != len(expected) or len(found) != len(expected):
                    raise SystemExit(
                        f"{name}/{source}/{mode}: {len(found)} rows against {len(expected)}"
                    )
                paper_side = merged[[f"{column}_paper" for column in COMPARED]]
                paper_side.columns = list(COMPARED)
                for column, gap in differences(merged, paper_side, COMPARED):
                    worst[column] = max(worst.get(column, 0.0), gap)
                p_found = merged["rho_structure_p_value"].to_numpy(dtype=np.float64)
                p_paper = merged["rho_structure_p_value_paper"].to_numpy(dtype=np.float64)
                rho = np.abs(merged["rho_structure_paper"].to_numpy(dtype=np.float64))
                usable = ~np.isnan(p_paper) & (p_paper > 1e-250) & (rho < 1 - 1e-9)
                relative = np.abs(p_found[usable] - p_paper[usable]) / p_paper[usable]
                worst["rho_structure_p_value (relative)"] = max(
                    worst.get("rho_structure_p_value (relative)", 0.0),
                    float(relative.max()) if relative.size else 0.0,
                )
                compared_rows += len(merged)
        print(f"{name}: groups compared across {len(sources)} sources", flush=True)
    paired_rows = 0
    if not arguments.skip_paired:
        paired_rows = check_paired(
            expected_paired, retained, survey_by_question, facets, worst, selected
        )
    print(f"group rows compared: {compared_rows}; paired rows compared: {paired_rows}")
    failed = False
    for column, gap in sorted(worst.items()):
        limit = 1e-9 if "relative" in column else arguments.tolerance
        flag = "ok" if gap <= limit else "MISMATCH"
        failed |= gap > limit
        print(f"  {column:40s} {gap:.3e} {flag}")
    return 1 if failed else 0


def check_paired(
    expected: pd.DataFrame,
    retained: dict[tuple[str, str], dict[str, pf.Cells]],
    surveys: dict[str, pf.Cells],
    facets: pf.Facets,
    worst: dict[str, float],
    selected: list[str],
) -> int:
    compared = 0
    keys = ["question", "model_key", "arm", "mode"]
    for (name, _model_key, _arm, mode), block in expected.groupby(keys):
        name, mode = str(name), str(mode)
        if name not in selected:
            continue
        sources = sorted(block["source"].unique())
        bases = sorted(block["base_source"].unique())
        runs = [retained.get((name, source), {}).get(mode) for source in (*sources, *bases)]
        if any(run is None for run in runs):
            continue
        common = pf.common_labels(*[run for run in runs if run is not None])
        survey = surveys[name].subset(common)
        for source, base_source in zip(sources, bases, strict=True):
            tuned = retained[(name, source)][mode].subset(common)
            base = retained[(name, base_source)][mode].subset(common)
            found = to_paper(pf.compare(survey, tuned, base, facets))
            rows = block[block["source"].eq(source)]
            merged = found.merge(
                rows, on=["group", "level"], suffixes=("", "_paper"), validate="one_to_one"
            )
            if len(merged) != len(rows):
                raise SystemExit(f"paired {name}/{source}/{mode}: {len(found)} against {len(rows)}")
            paper_side = merged[[f"{column}_paper" for column in PAIRED_COMPARED]]
            paper_side.columns = list(PAIRED_COMPARED)
            for column, gap in differences(merged, paper_side, PAIRED_COMPARED):
                worst[f"paired {column}"] = max(worst.get(f"paired {column}", 0.0), gap)
            compared += len(merged)
    return compared


if __name__ == "__main__":
    sys.exit(main())
