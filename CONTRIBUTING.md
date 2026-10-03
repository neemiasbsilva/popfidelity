# Contributing to popfidelity

Thank you for helping. This guide covers the toolchain, the checks a change must
pass, and the conventions the code follows.

## Toolchain

- Rust 1.85 or newer (`rustup`), for the core in `crates/popfidelity`.
- [uv](https://docs.astral.sh/uv/) for Python 3.11 or newer.
- R 4.2 or newer with Cargo, only for work on `r/`.

```bash
uv sync --locked --group dev --extra api --extra parquet
./run.sh test
./run.sh lint
```

`uv sync` builds the compiled extension with maturin. After changing Rust code, run
`uv sync` again before the Python tests, because `uv run --no-sync` keeps the old
extension.

## Checks

| Command | What it runs |
| --- | --- |
| `./run.sh test` | `cargo test` and pytest without live services |
| `./run.sh lint` | rustfmt, clippy, ruff, mypy strict, the style check and the R copy check |
| `./run.sh r` | `R CMD build` and `R CMD check --as-cran` on `r/` |
| `./run.sh parity` | the same inputs through Python and R, every table compared at 1e-12 |
| `./run.sh crosscheck` | the paper's tables recomputed from its repository |

Install the hooks once with `uvx pre-commit install`; they run the same checks on
the staged files.

## Conventions

- No comments in code, tests or shell scripts; names carry the meaning. Public
  functions get one docstring, `///` block or roxygen description of at most 300
  characters. `scripts/check_style.py` enforces both.
- The Rust core holds the numerics. Python and R only arrange inputs and outputs,
  so a new measure goes into `crates/popfidelity` first, then into both bindings,
  the registry in `crates/popfidelity/src/registry.rs` with its references in
  `docs/references.bib`, and the parity tables in `scripts/parity.py` and
  `tests/parity/parity.R`.
- After changing the core or the toy and CES example files, run `./run.sh sync`,
  which copies the core into `r/src/rust/core` for the R package and the example
  files into `r/inst/extdata` and `python/popfidelity/data`, where the packages
  find them without a clone.
- Column names of the scored tables are frozen from 0.1.0: `d_survey`, `d_model`,
  `score_adaptability`, `binding_component`, and the pooled row `group =
  "population"`, `level = "all"`.
- One version covers every package; change it with `scripts/bump_version.sh`.

## Commits and pull requests

Commit messages have a subject line `type: subject`, where the type is `feat`,
`fix`, `docs` or `chore`, and one body paragraph that says why. Stage files by
name rather than with `git add .`, and keep generated artifacts (vendored crates,
built tarballs, `target/`, raw elicitation records) out of commits.
