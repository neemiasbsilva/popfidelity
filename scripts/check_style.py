from __future__ import annotations

import ast
import io
import re
import sys
import tokenize
from collections.abc import Iterator
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOCSTRING_LIMIT = 300
PYTHON_PRAGMA = re.compile(r"#\s*(type:|noqa|pragma)")
SKIPPED_PARTS = {
    ".git",
    ".venv",
    "target",
    "node_modules",
    "__pycache__",
    ".mypy_cache",
    ".ruff_cache",
    ".pytest_cache",
    ".hypothesis",
    "site",
}
GENERATED = {
    Path("r/R/extendr-wrappers.R"),
}
GENERATED_FOLDERS = (Path("r/src/rust/core"), Path("r/man"), Path("r/src/rust/vendor"))
SHELL_FILES = (
    Path("r/configure"),
    Path("r/configure.win"),
    Path("r/cleanup"),
    Path("r/cleanup.win"),
)
MAKE_FILES = (Path("r/src/Makevars.in"), Path("r/src/Makevars.win.in"))


def tracked(path: Path) -> bool:
    relative = path.relative_to(ROOT)
    if any(part in SKIPPED_PARTS for part in relative.parts):
        return False
    if relative in GENERATED:
        return False
    return not any(relative.is_relative_to(folder) for folder in GENERATED_FOLDERS)


def files(pattern: str) -> Iterator[Path]:
    for path in sorted(ROOT.rglob(pattern)):
        if path.is_file() and tracked(path):
            yield path


def python_problems(path: Path) -> Iterator[str]:
    """Comments other than pragmas, docstrings on private names, and docstrings over the limit."""
    source = path.read_text(encoding="utf-8")
    for token in tokenize.generate_tokens(io.StringIO(source).readline):
        if token.type != tokenize.COMMENT:
            continue
        line = token.start[0]
        if line == 1 and token.string.startswith("#!"):
            continue
        if PYTHON_PRAGMA.match(token.string):
            continue
        yield f"{line}: comment: {token.string.strip()[:60]}"
    tree = ast.parse(source)
    if ast.get_docstring(tree, clean=False) is not None:
        yield "1: module docstring"
    for node in ast.walk(tree):
        if not isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
            continue
        docstring = ast.get_docstring(node, clean=False)
        if docstring is None:
            continue
        if node.name.startswith("_") and not node.name.startswith("__"):
            yield f"{node.lineno}: docstring on private name {node.name}"
        length = len(" ".join(docstring.split()))
        if length > DOCSTRING_LIMIT:
            yield f"{node.lineno}: docstring of {node.name} has {length} characters"


def rust_problems(path: Path) -> Iterator[str]:
    """Line or block comments other than `///` and `//!`, and doc blocks over the limit."""
    block: list[str] = []
    start = 0
    lines = path.read_text(encoding="utf-8").splitlines()
    for number, line in enumerate([*lines, ""], start=1):
        stripped = line.strip()
        if stripped.startswith("///") or stripped.startswith("//!"):
            if not block:
                start = number
            block.append(stripped[3:].strip())
            continue
        if block:
            length = len(" ".join(" ".join(block).split()))
            if length > DOCSTRING_LIMIT:
                yield f"{start}: doc comment has {length} characters"
            block = []
        code = strip_rust_strings(line)
        if "//" in code or "/*" in code:
            yield f"{number}: comment: {stripped[:60]}"


def strip_rust_strings(line: str) -> str:
    return re.sub(r'"(?:[^"\\]|\\.)*"', '""', re.sub(r"'(?:[^'\\]|\\.)'", "''", line))


def r_code(line: str) -> tuple[str, str | None]:
    quote: str | None = None
    escaped = False
    for position, character in enumerate(line):
        if quote is not None:
            if escaped:
                escaped = False
            elif character == "\\":
                escaped = True
            elif character == quote:
                quote = None
            continue
        if character in "\"'`":
            quote = character
        elif character == "#":
            return line[:position], line[position:]
    return line, None


def r_problems(path: Path) -> Iterator[str]:
    """Comments other than roxygen `#'` lines, and roxygen descriptions over the limit."""
    description: list[str] = []
    start = 0
    in_description = False
    lines = path.read_text(encoding="utf-8").splitlines()
    for number, line in enumerate([*lines, ""], start=1):
        stripped = line.strip()
        if stripped.startswith("#'"):
            text = stripped[2:].strip()
            if not in_description and not description and not text.startswith("@"):
                in_description = True
                start = number
            if text.startswith("@"):
                in_description = False
            elif in_description:
                description.append(text)
            continue
        if description:
            length = len(" ".join(" ".join(description).split()))
            if length > DOCSTRING_LIMIT:
                yield f"{start}: roxygen description has {length} characters"
        description = []
        in_description = False
        _, comment = r_code(line)
        if comment is not None:
            yield f"{number}: comment: {comment.strip()[:60]}"


def shell_problems(path: Path) -> Iterator[str]:
    """Comments other than the shebang, outside quotes and heredoc bodies."""
    lines = path.read_text(encoding="utf-8").splitlines()
    heredoc: str | None = None
    for number, line in enumerate(lines, start=1):
        if heredoc is not None:
            if line.strip() == heredoc:
                heredoc = None
            continue
        if number == 1 and line.startswith("#!"):
            continue
        marker = re.search(r"<<-?\s*['\"]?([A-Za-z_]+)['\"]?", line)
        quote: str | None = None
        previous = " "
        for character in line:
            if quote is not None:
                if character == quote:
                    quote = None
            elif character in "\"'":
                quote = character
            elif character == "#" and previous in " \t;(":
                yield f"{number}: comment: {line.strip()[:60]}"
                break
            previous = character
        if marker is not None:
            heredoc = marker.group(1)


def make_problems(path: Path) -> Iterator[str]:
    """Makefile comments, which the R build would otherwise carry along."""
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if line.lstrip().startswith("#"):
            yield f"{number}: comment: {line.strip()[:60]}"


def c_problems(path: Path) -> Iterator[str]:
    """C line and block comments."""
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        code = strip_rust_strings(line)
        if "//" in code or "/*" in code:
            yield f"{number}: comment: {line.strip()[:60]}"


def main() -> int:
    checks = [
        *((path, python_problems) for path in files("*.py")),
        *((path, rust_problems) for path in files("*.rs")),
        *((path, r_problems) for path in files("*.R")),
        *((path, shell_problems) for path in files("*.sh")),
        *((ROOT / path, shell_problems) for path in SHELL_FILES if (ROOT / path).exists()),
        *((ROOT / path, make_problems) for path in MAKE_FILES if (ROOT / path).exists()),
        *((path, c_problems) for path in files("*.c")),
    ]
    found = 0
    for path, check in checks:
        for problem in check(path):
            found += 1
            print(f"{path.relative_to(ROOT)}:{problem}")
    print(f"checked {len(checks)} files, {found} problems")
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main())
