from __future__ import annotations

import argparse
import json
import shutil
import sys
from collections.abc import Sequence
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING

import pandas as pd

from . import _core
from .aggregate import record_cells, retain, survey_cells
from .cells import Cells
from .elicit.runner import file_sha256
from .errors import FidelityError, SpecError
from .examples import path, synthetic, toy
from .facets import Facets, read_facets
from .io import read_table, write_cells, write_table
from .metrics import benchmarks, registry
from .pfs import across_questions, compare, score_cells, score_groups
from .questions import Question, read_questions
from .report import markdown
from .uncertainty import bootstrap, bootstrap_difference
from .variants import DEFAULT, Variant, variant

if TYPE_CHECKING:
    from .elicit import ElicitConfig
    from .elicit.runner import TokenEstimate

USAGE_ERROR = 2
BUDGET_REACHED = 3


def _facets(arguments: argparse.Namespace, labels: Sequence[str]) -> Facets | None:
    if arguments.facets is None:
        return None
    spec = read_facets(arguments.facets)
    if arguments.facets_table is not None:
        return spec.from_frame(read_table(arguments.facets_table))
    if spec.pattern is not None:
        return spec.from_labels(labels)
    raise SpecError("the facets spec has no label pattern; pass --facets-table")


def _variants(names: Sequence[str] | None) -> list[Variant] | None:
    if not names:
        return None
    if list(names) == ["all"]:
        from .variants import VARIANTS

        return list(VARIANTS)
    return [variant(name) for name in names]


def _questions(path: Path | None) -> dict[str, Question] | None:
    return None if path is None else read_questions(path)


IDENTITY_COLUMNS = ("source", "model", "mode", "replicate")


def _conditions(path: Path) -> list[tuple[dict[str, str], pd.DataFrame]]:
    frame = read_table(path)
    keys = [column for column in IDENTITY_COLUMNS if column in frame.columns]
    if not keys:
        return [({}, frame)]
    groups = frame.groupby(keys, sort=True, dropna=False)
    return [
        (dict(zip(keys, (str(value) for value in found), strict=True)), block)
        for found, block in groups
    ]


def _cells(frame: pd.DataFrame, questions: dict[str, Question] | None) -> dict[str, Cells]:
    names = list(dict.fromkeys(str(value) for value in frame["question"]))
    return {
        name: Cells.from_long(
            frame,
            question=name,
            options=None if questions is None or name not in questions else questions[name].labels,
        )
        for name in names
    }


def _retained(
    reference: Cells, model: Cells, min_valid: int
) -> tuple[Cells, Cells, dict[str, object]]:
    counts = dict(zip(model.labels, model.counts, strict=True)) if model.counts is not None else {}
    missing = sorted(set(reference.labels) - set(model.labels))
    few = sorted(
        label
        for label in reference.labels
        if min_valid and counts.get(label, min_valid) < min_valid
    )
    note: dict[str, object] = {
        "survey_cells": len(reference.labels),
        "model_cells": len(model.labels),
        "min_valid": min_valid,
        "dropped_not_in_model": missing,
        "dropped_below_min_valid": few,
    }
    if min_valid and model.counts is not None:
        reference, kept = retain(reference, {"model": model}, min_valid=min_valid)
        model = kept["model"]
    note["scored_cells"] = len(set(reference.labels) & set(model.labels))
    return reference, model, note


def _input(path: Path | None) -> dict[str, str] | None:
    return None if path is None else {"path": str(path), "sha256": file_sha256(path)}


def _write_score_manifest(
    arguments: argparse.Namespace, out: Path, retention: list[dict[str, object]], written: list[str]
) -> None:
    sidecar = arguments.model.with_name(arguments.model.name + ".provenance.json")
    model_provenance = None
    if sidecar.exists():
        model_provenance = json.loads(sidecar.read_text(encoding="utf-8"))
        model_provenance["matches_model_file"] = model_provenance.get(
            "cells_sha256"
        ) == file_sha256(arguments.model)
    manifest = {
        "library_version": _core.version(),
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "arguments": {
            key: value
            for key, value in vars(arguments).items()
            if key not in {"handler", "command"}
        },
        "inputs": {
            name: _input(getattr(arguments, name))
            for name in ("survey", "model", "questions", "facets", "facets_table")
        },
        "model_provenance": model_provenance,
        "retention": retention,
        "written": written,
    }
    (out / "score_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False, default=str) + "\n", encoding="utf-8"
    )


def command_score(arguments: argparse.Namespace) -> int:
    questions = _questions(arguments.questions)
    survey = _cells(read_table(arguments.survey), questions)
    chosen = _variants(arguments.variant)
    if arguments.round_pairs is not None:
        base_variants = chosen or [DEFAULT]
        chosen = [replace(item, round_pairs=arguments.round_pairs) for item in base_variants]
    conditions = [
        (identity, _cells(frame, questions)) for identity, frame in _conditions(arguments.model)
    ]
    out: Path = arguments.out
    groups: list[pd.DataFrame] = []
    paired: list[pd.DataFrame] = []
    retention: list[dict[str, object]] = []
    cells: list[pd.DataFrame] = []
    intervals: list[pd.DataFrame] = []
    base = arguments.base_source
    for identity, models in conditions:
        for name, model in models.items():
            if name not in survey:
                raise SpecError(f"the survey table has no question {name!r}")
            reference, model, note = _retained(survey[name], model, arguments.min_valid)
            retention.append({"question": name, **identity, **note})
            facets = _facets(arguments, reference.labels)
            labels = {"question": name, **identity}
            groups.append(score_groups(reference, model, facets, variants=chosen, identity=labels))
            cells.append(score_cells(reference, model, **labels))
            if arguments.bootstrap:
                frame = bootstrap(
                    reference,
                    model,
                    (chosen or [DEFAULT])[0],
                    draws=arguments.bootstrap,
                    seed=arguments.seed,
                )
                intervals.append(frame.assign(**labels))
            if base is None or identity.get("source") == base:
                continue
            match = {**identity, "source": base}
            partner = next((found for key, found in conditions if key == match), None)
            if partner is None or name not in partner:
                raise SpecError(f"no base condition {match} for question {name!r}")
            paired.append(
                compare(reference, model, partner[name], facets, variants=chosen, identity=labels)
            )
    table = pd.concat(groups, ignore_index=True)
    write_table(table, out / "groups.csv")
    write_table(pd.concat(cells, ignore_index=True), out / "cells.csv")
    keys = [column for column in table.columns if column in IDENTITY_COLUMNS]
    keys += ["group", "level", *(["variant"] if "variant" in table.columns else [])]
    write_table(across_questions(table, keys), out / "overall.csv")
    written = ["groups.csv", "cells.csv", "overall.csv"]
    if paired:
        write_table(pd.concat(paired, ignore_index=True), out / "paired.csv")
        written.append("paired.csv")
    if intervals:
        write_table(pd.concat(intervals, ignore_index=True), out / "bootstrap.csv")
        written.append("bootstrap.csv")
    _write_score_manifest(arguments, out, retention, written)
    written.append("score_manifest.json")
    population = table[table["group"].eq("population")]
    shown = [
        column
        for column in (
            "question",
            *IDENTITY_COLUMNS,
            "variant",
            "pfs",
            "score_accuracy",
            "score_adaptability",
            "score_structure",
            "score_center",
            "binding_component",
        )
        if column in population.columns
    ]
    print(population[shown].to_string(index=False))
    print(f"wrote {', '.join(written)} to {out}")
    return 0


def _side(
    path: Path, source: str | None, questions: dict[str, Question] | None
) -> dict[tuple[tuple[str, str], ...], tuple[dict[str, str], dict[str, Cells]]]:
    found = [
        (identity, frame)
        for identity, frame in _conditions(path)
        if source is None or identity.get("source") == source
    ]
    if not found:
        raise SpecError(f"{path} has no condition with source {source!r}")
    if source is None and len({identity.get("source") for identity, _ in found}) > 1:
        raise SpecError(f"{path} holds several sources; choose one with --source-a or --source-b")
    return {
        tuple(sorted((key, value) for key, value in identity.items() if key != "source")): (
            identity,
            _cells(frame, questions),
        )
        for identity, frame in found
    }


def _members(facets: Facets | None, labels: Sequence[str]) -> dict[tuple[str, str], list[str]]:
    found = {("population", "all"): list(labels)}
    if facets is not None:
        for family in facets.for_cells(labels).families:
            for level in family.levels:
                found[(family.name, level)] = [
                    label
                    for label, assigned in zip(labels, family.assignment, strict=True)
                    if assigned == level
                ]
    return found


def _summary(
    paired: pd.DataFrame, intervals: dict[tuple[str, str], tuple[float, float]]
) -> pd.DataFrame:
    keys = [(group, level) for group, level in zip(paired["group"], paired["level"], strict=True)]
    return pd.DataFrame(
        {
            **{column: paired[column] for column in paired.columns if column in IDENTITY_COLUMNS},
            "question": paired["question"],
            "group": paired["group"],
            "level": paired["level"],
            "n_cells": paired["n_cells"],
            "pfs_a": paired["pfs"],
            "pfs_b": paired["base_pfs"],
            "delta_pfs": paired["delta_pfs_vs_base"],
            "ci_low": [intervals[key][0] if key in intervals else float("nan") for key in keys],
            "ci_high": [intervals[key][1] if key in intervals else float("nan") for key in keys],
            "binding_a": paired["binding_component"],
            "binding_b": paired["base_binding_component"],
            "binding_changed": paired["binding_component"].fillna("")
            != paired["base_binding_component"].fillna(""),
        }
    )


def command_compare(arguments: argparse.Namespace) -> int:
    questions = _questions(arguments.questions)
    survey = _cells(read_table(arguments.survey), questions)
    chosen = _variants(arguments.variant)
    main_variant = (chosen or [DEFAULT])[0]
    first = _side(arguments.a, arguments.source_a, questions)
    second = _side(arguments.b, arguments.source_b, questions)
    full: list[pd.DataFrame] = []
    summaries: list[pd.DataFrame] = []
    for key, (identity, models) in first.items():
        if key not in second:
            raise SpecError(f"{arguments.b} has no condition to pair with {identity}")
        partner = second[key][1]
        for name, model in models.items():
            if name not in survey or name not in partner:
                raise SpecError(f"question {name!r} is not in the survey and both models")
            reference, other = survey[name], partner[name]
            if arguments.min_valid and model.counts is not None and other.counts is not None:
                reference, kept = retain(
                    reference, {"a": model, "b": other}, min_valid=arguments.min_valid
                )
                model, other = kept["a"], kept["b"]
            facets = _facets(arguments, reference.labels)
            labels = {"question": name, **{k: v for k, v in identity.items() if k != "source"}}
            paired = compare(reference, model, other, facets, variants=chosen, identity=labels)
            full.append(paired)
            rows = paired[paired["variant"].eq(main_variant.name)] if chosen else paired
            intervals: dict[tuple[str, str], tuple[float, float]] = {}
            if arguments.bootstrap:
                common = [
                    label
                    for label in reference.labels
                    if label in set(model.labels) & set(other.labels)
                ]
                for found, members in _members(facets, common).items():
                    drawn = bootstrap_difference(
                        reference.subset(members),
                        model.subset(members),
                        other.subset(members),
                        main_variant,
                        draws=arguments.bootstrap,
                        seed=arguments.seed,
                    )
                    low, high = drawn.loc[
                        drawn["metric"].eq("pfs"), ["ci_low", "ci_high"]
                    ].to_numpy(dtype=float)[0]
                    intervals[found] = (float(low), float(high))
            summaries.append(_summary(rows, intervals))
    out: Path = arguments.out
    write_table(pd.concat(full, ignore_index=True), out / "paired.csv")
    summary = pd.concat(summaries, ignore_index=True)
    write_table(summary, out / "comparison.csv")
    population = summary[summary["group"].eq("population")]
    print(population.to_string(index=False))
    print(
        f"wrote paired.csv and comparison.csv to {out}; "
        f"a is {arguments.source_a or arguments.a}, b is {arguments.source_b or arguments.b}"
    )
    return 0


def command_aggregate_survey(arguments: argparse.Namespace) -> int:
    questions = read_questions(arguments.questions)
    people = read_table(arguments.respondents)
    names = arguments.ask or list(questions)
    built: list[Cells] = []
    for name in names:
        built.append(
            survey_cells(people, questions[name], cell=arguments.cell, weight=arguments.weight)
        )
    write_cells(built, arguments.out, source="survey")
    print(
        f"wrote {sum(len(item) for item in built)} cells for {len(built)} questions "
        f"to {arguments.out}"
    )
    return 0


def _write_aggregate_provenance(
    config: ElicitConfig, arguments: argparse.Namespace, out: Path
) -> None:
    root = config.records / config.run
    files = {
        path.relative_to(root).as_posix(): file_sha256(path)
        for path in sorted(root.rglob("*"))
        if path.suffix in {".jsonl", ".json"}
    }
    provenance = {
        "library_version": _core.version(),
        "run": config.run,
        "replicate": config.replicate,
        "config": _input(arguments.config),
        "questions": _input(config.questions),
        "respondents": _input(config.respondents),
        "records_directory": str(root),
        "records_files": files,
        "cells_sha256": file_sha256(out),
    }
    sidecar = out.with_name(out.name + ".provenance.json")
    sidecar.write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")


def command_aggregate_records(arguments: argparse.Namespace) -> int:
    from .elicit import profile_ids, read_config
    from .elicit.records import read_records

    config = read_config(arguments.config)
    questions = read_questions(config.questions)
    people = read_table(config.respondents)
    people = people.assign(profile_id=profile_ids(people, config.context))
    records = read_records(config.records / config.run)
    built: list[pd.DataFrame] = []
    for name in config.ask or tuple(questions):
        for mode in config.modes:
            chosen = records[records["question"].eq(name) & records["mode"].eq(mode)]
            if chosen.empty:
                continue
            found = record_cells(
                records,
                people,
                questions[name],
                mode,
                cell=config.cell,
                respondent=config.respondent,
            )
            built.append(found.to_long(source=config.run, mode=mode, replicate=config.replicate))
    if not built:
        raise SpecError(f"no records under {config.records / config.run}")
    write_table(pd.concat(built, ignore_index=True), arguments.out)
    _write_aggregate_provenance(config, arguments, arguments.out)
    print(f"wrote model cells of run {config.run} to {arguments.out}")
    return 0


def _load_environment() -> None:
    try:
        from dotenv import load_dotenv
    except ImportError:
        return
    load_dotenv(Path.cwd() / ".env")


def _print_token_estimates(estimates: Sequence[TokenEstimate]) -> None:
    for item in estimates:
        if item.input_tokens_low is None:
            print(f"estimate {item.question}/{item.mode}: {item.pending} pending; {item.note}")
            continue
        print(
            f"estimate {item.question}/{item.mode}: {item.pending} pending, "
            f"input {item.input_tokens_low}-{item.input_tokens_high} tokens, "
            f"output {item.output_tokens_low}-{item.output_tokens_high} tokens "
            f"(max_tokens={item.max_tokens}, attempts={item.attempts})"
        )


def _print_actual_usage(config: ElicitConfig, questions: Sequence[str]) -> None:
    from .elicit.records import RecordStore

    store = RecordStore(config.records, config.run)
    for name in questions:
        manifest_path = store.manifest_path(name)
        if not manifest_path.exists():
            continue
        usage = json.loads(manifest_path.read_text()).get("usage")
        if usage is None:
            print(f"actual {name}: no usage reported by the backend")
        else:
            reasoning = usage.get("reasoning_tokens") or 0
            cost = usage.get("cost")
            print(
                f"actual {name}: input {usage['input_tokens']} tokens, "
                f"output {usage['output_tokens']} tokens"
                + (f" ({reasoning} reasoning)" if reasoning else "")
                + ("" if cost is None else f", cost ${cost:.4f} as reported")
            )


def command_elicit(arguments: argparse.Namespace) -> int:
    from .elicit import BudgetReached, estimate, read_config, run

    _load_environment()
    config = read_config(arguments.config)
    modes = None if arguments.mode == "all" else [arguments.mode]
    if arguments.token_count:
        _print_token_estimates(
            estimate(
                config, limit=arguments.limit, modes=modes, retry_failed=arguments.retry_failed
            )
        )
    try:
        summaries = run(
            config,
            limit=arguments.limit,
            modes=modes,
            retry_failed=arguments.retry_failed,
            dry_run=arguments.dry_run,
            progress=lambda message: print(message, flush=True),
        )
    except BudgetReached as stop:
        print(f"popfidelity: {stop}; the records so far are stored", file=sys.stderr)
        return BUDGET_REACHED
    for summary in summaries:
        print(
            f"{summary.question}/{summary.mode}: {summary.prompts} prompts, "
            f"{summary.requested} requested, {summary.ok} ok, {summary.failed} failed"
            + (f"; {summary.note}" if summary.note else "")
        )
    if arguments.token_count and not arguments.dry_run:
        names = list(dict.fromkeys(summary.question for summary in summaries))
        _print_actual_usage(config, names)
    return 0


def command_report(arguments: argparse.Namespace) -> int:
    manifest_path = arguments.manifest or arguments.groups.with_name("score_manifest.json")
    manifest = (
        json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else None
    )
    text = markdown(read_table(arguments.groups), title=arguments.title, manifest=manifest)
    if arguments.out is None:
        print(text)
    else:
        arguments.out.parent.mkdir(parents=True, exist_ok=True)
        arguments.out.write_text(text, encoding="utf-8")
        print(f"wrote {arguments.out}")
    return 0


def command_fetch_example(arguments: argparse.Namespace) -> int:
    destination: Path = arguments.dest
    if arguments.name == "ces":
        destination.mkdir(parents=True, exist_ok=True)
        sources = sorted(path("ces").iterdir())
        for source in sources:
            shutil.copy(source, destination)
        print(f"wrote {', '.join(source.name for source in sources)} to {destination}")
        return 0
    examples = toy() if arguments.name == "toy" else synthetic(seed=arguments.seed)
    survey = examples.pop("survey")
    write_cells([survey], destination / "survey_cells.csv", source="survey")
    frames = [cells.to_long(source=name) for name, cells in examples.items()]
    write_table(pd.concat(frames, ignore_index=True), destination / "model_cells.csv")
    print(f"wrote {destination / 'survey_cells.csv'} and {destination / 'model_cells.csv'}")
    return 0


def command_registry(arguments: argparse.Namespace) -> int:
    frame = benchmarks() if arguments.benchmarks else registry()
    if arguments.format == "json":
        print(json.dumps(frame.to_dict("records"), indent=2, ensure_ascii=False))
    elif arguments.format == "csv":
        print(frame.to_csv(index=False), end="")
    else:
        columns = ["id", "name", "tier"] if not arguments.benchmarks else ["id", "name", "licence"]
        print(frame[columns].to_string(index=False))
    return 0


def command_version(arguments: argparse.Namespace) -> int:
    print(_core.version())
    return 0


def parser() -> argparse.ArgumentParser:
    root = argparse.ArgumentParser(
        prog="popfidelity",
        description="Population fidelity of LLM-simulated survey responses (Anonymous, 2026).",
    )
    commands = root.add_subparsers(dest="command", required=True)

    scoring = commands.add_parser("score", help="score model cells against survey cells")
    scoring.add_argument("--survey", type=Path, required=True)
    scoring.add_argument("--model", type=Path, required=True)
    scoring.add_argument("--questions", type=Path, default=None)
    scoring.add_argument("--facets", type=Path, default=None)
    scoring.add_argument("--facets-table", type=Path, default=None)
    scoring.add_argument("--base-source", default=None)
    scoring.add_argument("--variant", nargs="*", default=None)
    scoring.add_argument("--round-pairs", type=int, default=None)
    scoring.add_argument("--min-valid", type=int, default=0)
    scoring.add_argument("--bootstrap", type=int, default=0)
    scoring.add_argument("--seed", type=int, default=0)
    scoring.add_argument("--out", type=Path, default=Path("scores"))
    scoring.set_defaults(handler=command_score)

    comparing = commands.add_parser("compare", help="compare two models against the same survey")
    comparing.add_argument("--survey", type=Path, required=True)
    comparing.add_argument("--a", type=Path, required=True)
    comparing.add_argument("--b", type=Path, required=True)
    comparing.add_argument("--source-a", default=None)
    comparing.add_argument("--source-b", default=None)
    comparing.add_argument("--questions", type=Path, default=None)
    comparing.add_argument("--facets", type=Path, default=None)
    comparing.add_argument("--facets-table", type=Path, default=None)
    comparing.add_argument("--variant", nargs="*", default=None)
    comparing.add_argument("--min-valid", type=int, default=0)
    comparing.add_argument("--bootstrap", type=int, default=0)
    comparing.add_argument("--seed", type=int, default=0)
    comparing.add_argument("--out", type=Path, default=Path("comparison"))
    comparing.set_defaults(handler=command_compare)

    aggregation = commands.add_parser("aggregate", help="build cell distributions")
    targets = aggregation.add_subparsers(dest="target", required=True)
    from_survey = targets.add_parser("survey", help="from respondent microdata")
    from_survey.add_argument("--respondents", type=Path, required=True)
    from_survey.add_argument("--questions", type=Path, required=True)
    from_survey.add_argument("--cell", default="cell_id")
    from_survey.add_argument("--weight", default=None)
    from_survey.add_argument("--ask", nargs="*", default=None)
    from_survey.add_argument("--out", type=Path, required=True)
    from_survey.set_defaults(handler=command_aggregate_survey)
    from_records = targets.add_parser("records", help="from elicited model records")
    from_records.add_argument("--config", type=Path, required=True)
    from_records.add_argument("--out", type=Path, required=True)
    from_records.set_defaults(handler=command_aggregate_records)

    elicitation = commands.add_parser("elicit", help="ask a model the survey questions")
    elicitation.add_argument("--config", type=Path, required=True)
    elicitation.add_argument("--limit", type=int, default=None)
    elicitation.add_argument("--mode", choices=("ntp", "fa", "all"), default="all")
    elicitation.add_argument("--retry-failed", action="store_true")
    elicitation.add_argument("--dry-run", action="store_true")
    elicitation.add_argument("--token-count", action="store_true")
    elicitation.set_defaults(handler=command_elicit)

    reporting = commands.add_parser("report", help="write a Markdown summary of a groups table")
    reporting.add_argument("--groups", type=Path, required=True)
    reporting.add_argument("--manifest", type=Path, default=None)
    reporting.add_argument("--title", default="Population fidelity")
    reporting.add_argument("--out", type=Path, default=None)
    reporting.set_defaults(handler=command_report)

    fetching = commands.add_parser("fetch-example", help="write a small example dataset")
    fetching.add_argument("name", choices=("toy", "synthetic", "ces"))
    fetching.add_argument("--dest", type=Path, default=Path("example"))
    fetching.add_argument("--seed", type=int, default=0)
    fetching.set_defaults(handler=command_fetch_example)

    listing = commands.add_parser("registry", help="list the catalogued measures")
    listing.add_argument("--benchmarks", action="store_true")
    listing.add_argument("--format", choices=("table", "csv", "json"), default="table")
    listing.set_defaults(handler=command_registry)

    showing = commands.add_parser("version", help="print the library version")
    showing.set_defaults(handler=command_version)
    return root


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point of the `popfidelity` and `popfid` commands."""
    arguments = parser().parse_args(argv)
    try:
        status: int = arguments.handler(arguments)
    except (SpecError, FidelityError, FileNotFoundError, KeyError) as error:
        print(f"popfidelity: {error}", file=sys.stderr)
        return USAGE_ERROR
    return status


if __name__ == "__main__":
    sys.exit(main())
