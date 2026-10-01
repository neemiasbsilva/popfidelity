from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

import popfidelity as pf
from popfidelity import (
    aggregate,
    alignment,
    baselines,
    dispersion,
    metrics,
    reliability,
    structure,
    uncertainty,
)
from popfidelity.io import read_cells, read_records, read_table

REPO = Path(__file__).resolve().parents[1]
R_SCRIPT = REPO / "tests" / "parity" / "parity.R"
OPTIONS = {
    "q1": ["Never", "Rarely", "Sometimes", "Often", "Always"],
    "q2": ["No", "Unsure", "Yes"],
}
SEXES = ("Female", "Male")
AGES = ("18-34", "35-54", "55+")
SOURCES = ("survey", "tuned", "base", "mixed")
TOLERANCE = 1e-12
P_VALUE_TOLERANCE = 1e-9
FLEISS_TABLE = np.array(
    [
        [0, 0, 0, 0, 14],
        [0, 2, 6, 4, 2],
        [0, 0, 3, 5, 6],
        [0, 3, 9, 2, 0],
        [2, 2, 8, 1, 1],
        [7, 7, 0, 0, 0],
        [3, 2, 6, 3, 0],
        [2, 5, 3, 2, 2],
        [6, 5, 2, 1, 0],
        [0, 2, 2, 3, 7],
    ],
    dtype=float,
)
QUESTIONS_YAML = """schema_version: 1
questions:
  - id: q1
    text: "How often? Is it {options}?"
    options: [Never, Rarely, Sometimes, Often, Always]
  - id: q2
    text: "Do you agree? Is it {options}?"
    options: ["No", Unsure, "Yes"]
"""
FACETS_YAML = """schema_version: 1
families:
  - name: sex
    levels: [Female, Male]
  - name: age
    levels: ["18-34", "35-54", "55+"]
labels:
  pattern: "^(?P<sex>[^|]+)\\\\|(?P<age>[^|]+)\\\\|\\\\d+$"
"""


def write(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False, float_format="%.17g")


def write_inputs(folder: Path) -> None:
    """Writes the shared survey, model, respondent and record inputs of the parity check."""
    rng = np.random.default_rng(20261001)
    labels = [f"{sex}|{age}|{index}" for sex in SEXES for age in AGES for index in range(4)]
    rows: list[dict[str, Any]] = []
    for question, options in OPTIONS.items():
        survey = rng.dirichlet(np.full(len(options), 2.0), size=len(labels))
        counts = rng.integers(30, 120, size=len(labels))
        tuned = 0.6 * survey + 0.4 * survey.mean(axis=0)
        base = rng.dirichlet(np.full(len(options), 2.0), size=len(labels))
        shares = {"survey": survey, "tuned": tuned, "base": base, "mixed": 0.5 * (tuned + base)}
        for source in SOURCES:
            for position, cell in enumerate(labels):
                for option, share in zip(options, shares[source][position], strict=True):
                    rows.append(
                        {
                            "cell_id": cell,
                            "question": question,
                            "option": option,
                            "share": share,
                            "n": float(counts[position]) if source == "survey" else np.nan,
                            "source": source,
                        }
                    )
    folder.mkdir(parents=True, exist_ok=True)
    write(pd.DataFrame(rows), folder / "cells.csv")
    (folder / "questions.yaml").write_text(QUESTIONS_YAML, encoding="utf-8")
    (folder / "facets.yaml").write_text(FACETS_YAML, encoding="utf-8")
    respondents = pd.DataFrame(
        {
            "respondent_id": [f"r{index:03d}" for index in range(240)],
            "cell_id": rng.choice(labels, size=240),
            "q1": rng.choice([*OPTIONS["q1"], ""], size=240),
            "weight": rng.uniform(0.5, 2.0, size=240),
        }
    )
    respondents["profile_id"] = respondents["cell_id"]
    write(respondents, folder / "respondents.csv")
    canonical = [f"{letter}. {label}" for letter, label in zip("ABCDE", OPTIONS["q1"], strict=True)]
    records = folder / "records" / "q1"
    records.mkdir(parents=True, exist_ok=True)
    with (records / "fa.jsonl").open("w", encoding="utf-8") as handle:
        for respondent in respondents["respondent_id"]:
            answer = str(rng.choice(canonical))
            status = "failed" if rng.uniform() < 0.05 else "ok"
            record = {
                "schema_version": 3,
                "run": "parity",
                "question": "q1",
                "mode": "fa",
                "prompt_id": respondent,
                "status": status,
                "result": {"answer": answer} if status == "ok" else None,
            }
            handle.write(json.dumps(record) + "\n")
    with (records / "ntp.jsonl").open("w", encoding="utf-8") as handle:
        for cell in labels:
            distribution = rng.dirichlet(np.ones(5))
            record = {
                "schema_version": 3,
                "run": "parity",
                "question": "q1",
                "mode": "ntp",
                "prompt_id": cell,
                "status": "ok",
                "result": {
                    "mass": 0.9,
                    "shares": dict(zip(OPTIONS["q1"], map(float, distribution), strict=True)),
                },
            }
            handle.write(json.dumps(record) + "\n")


def python_tables(folder: Path) -> dict[str, pd.DataFrame]:
    """Every parity table computed with the Python package."""
    questions = pf.read_questions(folder / "questions.yaml")
    spec = pf.read_facets(folder / "facets.yaml")
    sources = {
        source: read_cells(folder / "cells.csv", questions, source=source) for source in SOURCES
    }
    survey, tuned, base, mixed = (sources[source] for source in SOURCES)
    variants = [*pf.VARIANTS, pf.Variant(name="rounded", round_pairs=10)]
    groups, paired, cells, distances, runs = [], [], [], [], []
    for question in OPTIONS:
        facets = spec.from_labels(survey[question].labels)
        identity = {"question": question}
        groups.append(
            pf.score_groups(
                survey[question], tuned[question], facets, variants=variants, identity=identity
            )
        )
        paired.append(
            pf.compare(
                survey[question],
                tuned[question],
                base[question],
                facets,
                variants=variants,
                identity=identity,
            )
        )
        cells.append(pf.score_cells(survey[question], tuned[question], question=question))
        for metric in metrics.NAMES:
            values = metrics.distance(survey[question], tuned[question], metric)
            distances.append(
                pd.DataFrame(
                    {
                        "question": question,
                        "metric": metric,
                        "cell_id": list(survey[question].labels),
                        "value": values,
                    }
                )
            )
        for replicate, condition in enumerate((tuned, base, mixed), start=1):
            runs.append(
                pf.score_groups(
                    survey[question],
                    condition[question],
                    facets,
                    identity={"question": question, "model": "m", "replicate": replicate},
                )
            )
    tables: dict[str, pd.DataFrame] = {
        "groups": pd.concat(groups, ignore_index=True),
        "paired": pd.concat(paired, ignore_index=True),
        "cells": pd.concat(cells, ignore_index=True),
        "distances": pd.concat(distances, ignore_index=True),
    }
    tables["overall"] = pf.across_questions(tables["groups"], ["variant", "group", "level"])
    tables["replicates"] = pf.across_replicates(
        pd.concat(runs, ignore_index=True),
        ["question", "model", "group", "level"],
        spread=["pfs", "score_accuracy"],
        pool_by=["question"],
    )
    first, model = survey["q1"], tuned["q1"]
    counted = pf.Cells(model.labels, model.options, model.shares, first.counts, model.question)
    facets = spec.from_labels(first.labels)
    tables["pairwise"] = pd.DataFrame(
        {
            "nemd": metrics.pairwise(first),
            "total_variation": metrics.pairwise(first, "total_variation"),
        }
    )
    tables["summaries"] = pd.DataFrame(
        {
            "cell_id": list(first.labels),
            "entropy": metrics.entropy(first),
            "normalised_entropy": metrics.normalised_entropy(first),
            "effective_categories": metrics.effective_categories(first),
            "collision": metrics.collision(first),
            "modal_concentration": metrics.modal_concentration(first),
            "normalised_variance": dispersion.normalised_variance(first),
            "opinionqa_alignment": alignment.opinionqa_alignment(first.shares, model.shares),
            "globalopinionqa_similarity": alignment.globalopinionqa_similarity(
                first.shares, model.shares
            ),
            "subpop_distance": alignment.subpop_distance(first.shares, model.shares),
        }
    )
    tables["bootstrap"] = uncertainty.bootstrap(first, model, draws=200, seed=7)
    tables["permutation"] = uncertainty.permutation_null(first, model, draws=99, seed=7)
    tables["support"] = dispersion.support_collapse(first, model, threshold=0.05)
    tables["modal"] = dispersion.modal_collapse(first, model)
    tables["quality"] = structure.quality_table(first, model)
    tables["nulls"] = baselines.null_scores(first, seed=11)
    tables["curve"] = alignment.threshold_curve(metrics.distance(first, model, "nemd"))
    measures: dict[str, float] = {
        "sd_ratio_pooled": dispersion.sd_ratio(first, model),
        "sd_ratio_within": dispersion.sd_ratio(first, model, within=True),
        **dispersion.diversity_ratios(first, model),
        **dispersion.stereotyping(first, counted),
        **{f"association_{key}": value for key, value in dispersion.association(first).items()},
        **dispersion.gap_inflation(first, model, facets, "age", from_option=3),
        **{
            f"meister_{key}": value
            for key, value in alignment.meister_alignment(first.shares, model.shares).items()
        },
        "simbench": alignment.simbench_score(first.shares, model.shares),
        "simbench_per_item": alignment.simbench_score(first.shares, model.shares, per_item=True),
        "opinionqa_representativeness": alignment.opinionqa_representativeness(
            [(first.shares, model.shares)]
        ),
        "opinionqa_steerability": alignment.opinionqa_steerability(
            [first.shares[0], first.shares[1]], [model.shares[:3], model.shares[3:6]]
        ),
        "subpop_noise_floor": alignment.subpop_noise_floor(first.shares[0], 100, draws=200, seed=5),
        **{
            f"mantel_{key}": float(value)
            for key, value in structure.structure_test(
                first, model, permutations=199, seed=3
            ).items()
        },
    }
    survey_pairs = metrics.pairwise(first)
    model_pairs = metrics.pairwise(model)
    for method in ("spearman", "pearson", "kendall"):
        statistic, p_value = structure.correlation(survey_pairs, model_pairs, method)
        measures[method] = statistic
        measures[f"{method}_p_value"] = p_value
    ratings = first.shares[:, :4] * 10
    measures["icc_oneway"] = reliability.icc(ratings, "oneway")
    measures["icc_consistency_average"] = reliability.icc(ratings, "consistency", average=True)
    measures["icc_agreement"] = reliability.icc(ratings, "agreement")
    measures["cronbach_alpha"] = reliability.cronbach_alpha(ratings)
    measures["krippendorff_ordinal"] = reliability.krippendorff_alpha(np.round(ratings), "ordinal")
    measures["krippendorff_interval"] = reliability.krippendorff_alpha(
        np.round(ratings), "interval"
    )
    measures["fleiss_kappa"] = reliability.fleiss_kappa(FLEISS_TABLE)
    measures["above_null"] = baselines.above_null(0.8, 0.3)
    measures["t_quantile"] = uncertainty.student_t_quantile(0.975, 7.5)
    centre, half = uncertainty.mean_interval([0.31, 0.35, 0.29])
    measures["mean_interval_centre"] = centre
    measures["mean_interval_half"] = half
    for index, value in enumerate(uncertainty.pooled_t_interval([0.1, 0.2, np.nan], [3, 2, 1])):
        measures[f"pooled_interval_{index + 1}"] = float(value)
    group, share = alignment.opinionqa_consistency(
        pd.DataFrame(first.shares[:6, :3], columns=["a", "b", "c"])
    )
    measures["consistency_share"] = share
    tables["measures"] = pd.DataFrame({"measure": list(measures), "value": list(measures.values())})
    tables["labels"] = pd.DataFrame(
        {
            "measure": ["consistency_group", *(f"band_{index}" for index in range(6))],
            "text": [group, *structure.quality_bands([0.0, 0.05, 0.1, 0.15, 0.3, 0.31])],
        }
    )
    respondents = read_table(folder / "respondents.csv")
    tables["aggregated"] = aggregate.survey_cells(
        respondents, questions["q1"], weight="weight"
    ).to_long()
    records = read_records(folder / "records")
    elicited = [
        aggregate.record_cells(records, respondents, questions["q1"], mode).to_long(mode=mode)
        for mode in ("fa", "ntp")
    ]
    tables["records"] = pd.concat(elicited, ignore_index=True)
    return tables


def compare(python_folder: Path, r_folder: Path) -> list[str]:
    """Differences between the Python and R tables: columns, rows, numbers and labels."""
    problems: list[str] = []
    for path in sorted(python_folder.glob("*.csv")):
        other = r_folder / path.name
        if not other.exists():
            problems.append(f"{path.name}: R wrote no table")
            continue
        left = read_table(path)
        right = read_table(other)
        if list(left.columns) != list(right.columns):
            problems.append(f"{path.name}: columns {list(left.columns)} != {list(right.columns)}")
            continue
        if len(left) != len(right):
            problems.append(f"{path.name}: {len(left)} rows in Python, {len(right)} in R")
            continue
        for column in left.columns:
            first, second = left[column], right[column]
            numeric = pd.api.types.is_numeric_dtype(first) and pd.api.types.is_numeric_dtype(second)
            if numeric and not pd.api.types.is_bool_dtype(first):
                tolerance = P_VALUE_TOLERANCE if "p_value" in column else TOLERANCE
                a = first.to_numpy(dtype=np.float64)
                b = second.to_numpy(dtype=np.float64)
                close = np.isclose(a, b, rtol=tolerance, atol=tolerance, equal_nan=True)
                if not close.all():
                    worst = int(np.argmax(np.where(close, 0.0, np.abs(a - b))))
                    problems.append(
                        f"{path.name}:{column}: {int((~close).sum())} values differ, "
                        f"row {worst}: {a[worst]!r} vs {b[worst]!r}"
                    )
            else:
                a_text = first.astype(object).where(first.notna(), "").astype(str)
                b_text = second.astype(object).where(second.notna(), "").astype(str)
                differ = a_text.to_numpy() != b_text.to_numpy()
                if differ.any():
                    row = int(np.argmax(differ))
                    problems.append(
                        f"{path.name}:{column}: {int(differ.sum())} labels differ, "
                        f"row {row}: {a_text.iloc[row]!r} vs {b_text.iloc[row]!r}"
                    )
    return problems


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Compare the Python and R packages on shared inputs: write the inputs and the "
        "Python tables, run tests/parity/parity.R, and compare every table."
    )
    parser.add_argument("command", choices=("inputs", "compare", "run"))
    parser.add_argument("folder", type=Path)
    arguments = parser.parse_args(argv)
    folder: Path = arguments.folder
    if arguments.command in ("inputs", "run"):
        if folder.exists():
            shutil.rmtree(folder)
        write_inputs(folder)
        for name, frame in python_tables(folder).items():
            write(frame, folder / "python" / f"{name}.csv")
        print(f"wrote the inputs and the Python tables to {folder}")
    if arguments.command == "run":
        rscript = shutil.which("Rscript")
        if rscript is None:
            print("Rscript is not on the PATH", file=sys.stderr)
            return 2
        subprocess.run([rscript, str(R_SCRIPT), str(folder)], check=True)
    if arguments.command in ("compare", "run"):
        problems = compare(folder / "python", folder / "r")
        for problem in problems:
            print(problem)
        count = len(list((folder / "python").glob("*.csv")))
        print(f"{count} tables compared, {len(problems)} differences")
        return 1 if problems else 0
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
