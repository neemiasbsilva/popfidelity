from __future__ import annotations

import argparse
import difflib
import json
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ElementTree
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "docs"))

from bibliography import entries  # noqa: E402

AGENT = "popfidelity-reference-check (https://github.com/CriticalMaking/popfidelity)"
ATOM = "{http://www.w3.org/2005/Atom}"
TITLE_AGREEMENT = 0.85


def words(text: str) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", text.lower()))


def agreement(first: str, second: str) -> float:
    """Similarity of two titles after case and punctuation are dropped; one inside the other
    counts as agreement, which covers subtitles.
    """
    left, right = words(first), words(second)
    if left and right and (left in right or right in left):
        return 1.0
    return difflib.SequenceMatcher(None, left, right).ratio()


def fetch(url: str) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": AGENT})
    for attempt in range(4):
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                return bytes(response.read())
        except urllib.error.HTTPError as error:
            if error.code == 404:
                raise
            time.sleep(2**attempt)
        except urllib.error.URLError:
            time.sleep(2**attempt)
    return fetch(url)


def crossref(doi: str) -> tuple[str, int | None]:
    """The registered title and year of a DOI."""
    record = json.loads(fetch(f"https://api.crossref.org/works/{urllib.parse.quote(doi)}"))
    message = record["message"]
    title = " ".join([*(message.get("title") or [""]), *(message.get("subtitle") or [])])
    issued = (message.get("issued") or {}).get("date-parts") or [[None]]
    return title, issued[0][0]


def arxiv(identifiers: list[str]) -> dict[str, tuple[str, int]]:
    """Titles and first-version years of arXiv identifiers, a hundred per request."""
    found: dict[str, tuple[str, int]] = {}
    for start in range(0, len(identifiers), 100):
        batch = identifiers[start : start + 100]
        query = urllib.parse.urlencode({"id_list": ",".join(batch), "max_results": len(batch)})
        feed = ElementTree.fromstring(fetch(f"http://export.arxiv.org/api/query?{query}"))
        for entry in feed.iter(f"{ATOM}entry"):
            link = entry.findtext(f"{ATOM}id") or ""
            identifier = re.sub(r"v\d+$", "", link.rsplit("/abs/", 1)[-1])
            title = " ".join((entry.findtext(f"{ATOM}title") or "").split())
            year = int((entry.findtext(f"{ATOM}published") or "0")[:4])
            found[identifier] = (title, year)
        time.sleep(3)
    return found


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Check every DOI in docs/references.bib against Crossref and every arXiv "
        "identifier against arXiv: the title must agree and the year must be close."
    )
    parser.add_argument("--keys", nargs="*", default=None)
    arguments = parser.parse_args()
    library = {
        key: entry
        for _, key, entry in entries((ROOT / "docs" / "references.bib").read_text(encoding="utf-8"))
        if arguments.keys is None or key in arguments.keys
    }
    problems: list[str] = []
    with_doi = {key: entry for key, entry in library.items() if "doi" in entry}

    def check_doi(key: str) -> str | None:
        entry = with_doi[key]
        try:
            title, year = crossref(entry["doi"])
        except urllib.error.HTTPError as error:
            return f"{key}: doi {entry['doi']} answered {error.code}"
        score = agreement(entry.get("title", ""), title)
        if score < TITLE_AGREEMENT:
            return f"{key}: title {entry.get('title')!r} but Crossref has {title!r} ({score:.2f})"
        if year is not None and abs(int(entry.get("year", year)) - year) > 1:
            return f"{key}: year {entry.get('year')} but Crossref has {year}"
        return None

    with ThreadPoolExecutor(max_workers=4) as pool:
        problems += [problem for problem in pool.map(check_doi, with_doi) if problem]
    with_arxiv = {key: entry["eprint"] for key, entry in library.items() if "eprint" in entry}
    registered = arxiv(sorted(set(with_arxiv.values())))
    for key, identifier in with_arxiv.items():
        if identifier not in registered:
            problems.append(f"{key}: arXiv {identifier} not found")
            continue
        title, year = registered[identifier]
        stated = (library[key].get("title", ""), library[key].get("note", ""))
        score = max(agreement(text, title) for text in stated)
        if score < TITLE_AGREEMENT and words(title) not in words(stated[1]):
            problems.append(f"{key}: title {library[key].get('title')!r} but arXiv has {title!r}")
        if abs(int(library[key].get("year", year)) - year) > 1 and "doi" not in library[key]:
            problems.append(f"{key}: year {library[key].get('year')} but arXiv has {year}")
    unverifiable = [
        key for key, entry in library.items() if "doi" not in entry and "eprint" not in entry
    ]
    for problem in problems:
        print(problem)
    print(
        f"{len(with_doi)} DOIs and {len(with_arxiv)} arXiv identifiers checked, "
        f"{len(unverifiable)} entries without either, {len(problems)} problems"
    )
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
