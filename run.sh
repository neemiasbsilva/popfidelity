#!/usr/bin/env bash
source "$(dirname "${BASH_SOURCE[0]}")/scripts/_common.sh"

usage() {
    cat <<'USAGE'
run.sh — popfidelity development driver.

Usage:
  ./run.sh test [pytest arguments...]     Rust and Python tests without live services
  ./run.sh lint                            rustfmt, clippy, ruff, mypy and the style check
  ./run.sh rust                            cargo test for the workspace
  ./run.sh python [pytest arguments...]   pytest without live, parity or crosscheck tests
  ./run.sh r                               build and check the R package (needs R and Rust)
  ./run.sh parity [FOLDER]                 compare the Python and R tables (needs the R package)
  ./run.sh crosscheck [arguments...]       recompute the paper's tables from its repository
  ./run.sh docs                            build the documentation site into site/
  ./run.sh examples                        rescore the toy and CES examples into their folders
  ./run.sh sync                            copy the core and the example files into the packages

The Python commands run through uv on the locked environment; the R package
needs R 4.2 or newer with Cargo, as r/DESCRIPTION states.
USAGE
}

OFFLINE_MARKERS="not live_api and not live_local and not parity_r and not crosscheck"

run_rust_tests() {
    require_cargo
    cargo test --workspace --all-targets
}

run_python_tests() {
    require_uv
    uv run --locked pytest -m "$OFFLINE_MARKERS" "$@"
}

run_lint() {
    require_cargo
    require_uv
    cargo fmt --all --check
    cargo clippy --workspace --all-targets -- -D warnings
    uv run --locked ruff format --check python tests scripts examples
    uv run --locked ruff check python tests scripts examples
    uv run --locked mypy
    uv run --locked python scripts/check_style.py
    scripts/r_sync.sh --check
}

run_r_check() {
    require_rscript
    require_cargo
    scripts/r_sync.sh --check
    local scratch
    scratch="$(mktemp -d)"
    trap 'rm -rf "$scratch"' RETURN
    (cd "$scratch" && R CMD build --no-manual "$REPO_ROOT/r" && R CMD check --as-cran --no-manual popfidelity_*.tar.gz)
}

run_examples() {
    require_uv
    local results=examples/ces/results/ollama-qwen3-vl-2b
    uv run --locked python examples/toy/generate.py
    uv run --locked popfidelity aggregate records \
        --config examples/ces/elicit/ollama.yaml --out "$results/model_cells.csv"
    uv run --locked popfidelity score \
        --survey examples/ces/data/survey_cells.csv --model "$results/model_cells.csv" \
        --questions examples/ces/questions.yaml --facets examples/ces/facets.yaml \
        --min-valid 20 --bootstrap 1000 --seed 20240110 --out "$results"
    uv run --locked popfidelity report \
        --groups "$results/groups.csv" --title "CES 2024 and qwen3-vl:2b on Ollama" \
        --out "$results/report.md"
    scripts/r_sync.sh
}

command_name="${1:-test}"
if [[ $# -gt 0 ]]; then
    shift
fi

case "$command_name" in
    -h|--help|help) usage ;;
    test) run_rust_tests; run_python_tests "$@" ;;
    lint) run_lint ;;
    rust) run_rust_tests ;;
    python) run_python_tests "$@" ;;
    r) run_r_check ;;
    parity) require_uv; uv run --locked python scripts/parity.py run "${1:-$(mktemp -d)/parity}" ;;
    crosscheck) require_uv; uv run --locked python scripts/crosscheck_paper.py "$@" ;;
    docs) require_uv; uv run --locked --group docs mkdocs build --strict ;;
    examples) run_examples ;;
    sync) scripts/r_sync.sh ;;
    *) echo "Unknown command: $command_name" >&2; usage >&2; exit 2 ;;
esac
