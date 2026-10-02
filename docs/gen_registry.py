from __future__ import annotations

import sys
from pathlib import Path

import mkdocs_gen_files

from popfidelity.metrics import benchmarks, registry

sys.path.insert(0, str(Path(__file__).resolve().parent))

from bibliography import (
    BIBLIOGRAPHY,
    DASH,
    FAMILIES,
    MEASURE_HEADER,
    TIERS,
    entries,
    full,
    short,
    surnames,
)


def cited(keys: str, library: dict[str, dict[str, str]]) -> str:
    """Short citations of a comma-separated key list, linked to the references page."""
    found = [key.strip() for key in keys.split(",") if key.strip()]
    return (
        "; ".join(
            f"[{short(library[key])}](references.md#{key})" for key in found if key in library
        )
        or DASH
    )


def cell(text: str) -> str:
    return text.replace("|", "\\|").replace("\n", " ")


library = {key: entry for _, key, entry in entries(BIBLIOGRAPHY.read_text(encoding="utf-8"))}
measures = registry()
with mkdocs_gen_files.open("measures.md", "w") as page:
    page.write("# Measures\n\n")
    page.write(
        f"The registry lists {len(measures)} measures. Each names the work it comes from and "
        "the work that applied it to language-model survey responses; the status says whether a "
        "measure ships in 0.1, is planned, or is documented only. Python, R and the command "
        "line (`popfidelity registry`) read the same registry.\n\n"
    )
    for family, title in FAMILIES.items():
        block = measures[measures["family"] == family]
        if block.empty:
            continue
        page.write(f"## {title}\n\n{MEASURE_HEADER}\n| {' | '.join(['---'] * 7)} |\n")
        for record in block.to_dict(orient="records"):
            row = {str(name): str(value) for name, value in record.items()}
            names = " / ".join(f"`{name}`" for name in (row["python"], row["r"]) if name) or DASH
            columns = [
                cell(row["name"]),
                f"`{cell(row['formula'])}`",
                f"{cell(row['range'])}, {cell(row['better'])}",
                cited(row["origin"], library),
                cited(row["applied"], library),
                cell(names),
                TIERS.get(row["tier"], row["tier"]),
            ]
            page.write(f"| {' | '.join(columns)} |\n")
        page.write("\n")
with mkdocs_gen_files.open("benchmarks.md", "w") as page:
    page.write("# Benchmarks\n\nBenchmarks whose official scores the registry documents.\n\n")
    page.write("| Benchmark | Score | Licence | Reference |\n| --- | --- | --- | --- |\n")
    for record in benchmarks().to_dict(orient="records"):
        row = {str(name): str(value) for name, value in record.items()}
        columns = [
            cell(row["name"]),
            cell(row["score"]),
            cell(row["licence"]),
            cited(row["reference"], library),
        ]
        page.write(f"| {' | '.join(columns)} |\n")
with mkdocs_gen_files.open("references.md", "w") as page:
    page.write(
        "# References\n\nEvery work the registry cites, with its DOI or arXiv identifier.\n\n"
    )
    for key, entry in sorted(
        library.items(),
        key=lambda item: (surnames(item[1].get("author", "z"))[0].lower(), item[1].get("year", "")),
    ):
        page.write(f'<a id="{key}"></a>{full(entry)}\n\n')
