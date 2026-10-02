from __future__ import annotations

import re
from collections.abc import Iterator
from pathlib import Path

BIBLIOGRAPHY = Path(__file__).resolve().parent / "references.bib"
FAMILIES = {
    "pfs": "Population Fidelity Score",
    "distance": "Distances between answer distributions",
    "alignment": "Alignment scores from the literature",
    "dispersion": "Dispersion and homogenisation",
    "structure": "Structure across subgroups and questions",
    "reliability": "Reliability, steerability and elicitation artefacts",
    "artefact": "Elicitation artefacts",
    "individual": "Individual-level prediction",
    "effect": "Effect-level and causal validity",
    "inference": "Inference and uncertainty",
    "text": "Free-text measures (documented only)",
}
DASH = chr(0x2013)
MEASURE_HEADER = "| Measure | Formula | Range | Origin | Applied to LLMs | Python / R | Status |"
TIERS = {"1": "0.1", "2": "planned 0.2", "3": "planned 0.3", "R": "reference only"}
ACCENTS = {
    "\\'": {"a": "á", "e": "é", "i": "í", "o": "ó", "u": "ú", "E": "É", "c": "ć", "s": "ś"},
    '\\"': {"a": "ä", "o": "ö", "u": "ü", "A": "Ä", "O": "Ö", "U": "Ü", "e": "ë", "i": "ï"},
    "\\`": {"a": "à", "e": "è", "o": "ò"},
    "\\~": {"n": "ñ", "a": "ã", "o": "õ"},
    "\\c": {"c": "ç"},
    "\\v": {"s": "š", "c": "č", "z": "ž", "r": "ř", "e": "ě"},
    "\\^": {"o": "ô", "e": "ê", "a": "â"},
}


def entries(text: str) -> Iterator[tuple[str, str, dict[str, str]]]:
    """Every BibTeX entry as its type, key and fields, reading nested braces."""
    for found in re.finditer(r"@(\w+)\s*\{\s*([^,\s]+)\s*,", text):
        kind, key = found.group(1).lower(), found.group(2)
        depth, position = 1, found.end()
        while depth and position < len(text):
            depth += {"{": 1, "}": -1}.get(text[position], 0)
            position += 1
        body = text[found.end() : position - 1]
        yield kind, key, dict(fields(body))


def fields(body: str) -> Iterator[tuple[str, str]]:
    """The `name = {value}` pairs of one entry body."""
    position = 0
    pattern = re.compile(r"\s*(\w+)\s*=\s*")
    while True:
        found = pattern.match(body, position)
        if found is None:
            return
        position = found.end()
        if body[position] == "{":
            depth, start = 1, position + 1
            position += 1
            while depth:
                depth += {"{": 1, "}": -1}.get(body[position], 0)
                position += 1
            value = body[start : position - 1]
        else:
            end = body.find(",", position)
            end = len(body) if end < 0 else end
            value = body[position:end].strip().strip('"')
            position = end
        yield found.group(1).lower(), plain(value)
        comma = body.find(",", position)
        if comma < 0:
            return
        position = comma + 1


def plain(value: str) -> str:
    """LaTeX accents, escapes and braces turned into plain Unicode text."""
    for command, letters in ACCENTS.items():
        for letter, accented in letters.items():
            for form in (
                f"{{{command}{{{letter}}}}}",
                f"{{{command}{letter}}}",
                f"{command}{{{letter}}}",
            ):
                value = value.replace(form, accented)
            value = value.replace(f"{command}{letter}", accented)
    value = value.replace("\\&", "&").replace("--", DASH).replace("~", " ")
    value = re.sub(r"\\[a-zA-Z]+\s*", "", value)
    return " ".join(value.replace("{", "").replace("}", "").split())


def surnames(authors: str) -> list[str]:
    """Family names of a BibTeX author list."""
    names = []
    for person in authors.split(" and "):
        person = person.strip()
        names.append(person.split(",")[0].strip() if "," in person else person.split()[-1])
    return names


def short(entry: dict[str, str]) -> str:
    """`Surname (year)`, `Surname and Surname (year)` or `Surname et al. (year)`."""
    names = surnames(entry.get("author", entry.get("title", "Anonymous")))
    who = (
        names[0]
        if len(names) == 1
        else " and ".join(names)
        if len(names) == 2
        else f"{names[0]} et al."
    )
    return f"{who} ({entry.get('year', 'n.d.')})"


def link(entry: dict[str, str]) -> str:
    """The entry's DOI, arXiv or URL link in Markdown, or an empty string."""
    if "doi" in entry:
        return f"[doi:{entry['doi']}](https://doi.org/{entry['doi']})"
    if "eprint" in entry:
        return f"[arXiv:{entry['eprint']}](https://arxiv.org/abs/{entry['eprint']})"
    if "url" in entry:
        return f"[link]({entry['url']})"
    return entry.get("note", "")


def full(entry: dict[str, str]) -> str:
    """One bibliography line: authors, year, title, venue and link."""
    venue = (
        entry.get("journal")
        or entry.get("booktitle")
        or entry.get("publisher")
        or entry.get("howpublished", "")
    )
    authors = ", ".join(surnames(entry.get("author", "")))
    parts = [f"{authors} ({entry.get('year', 'n.d.')}). {entry.get('title', '')}."]
    if venue:
        parts.append(f"*{venue}*.")
    if link(entry):
        parts.append(link(entry))
    return " ".join(parts)
