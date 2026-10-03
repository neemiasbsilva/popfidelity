#!/usr/bin/env bash
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"

usage() {
    cat <<'USAGE'
r_sync.sh — copy the Rust core into the R package, which must build on its own, and the
toy and CES example files into the R and Python packages.

Usage:
  scripts/r_sync.sh           rewrite r/src/rust/core, r/inst/extdata and python/popfidelity/data
  scripts/r_sync.sh --check   exit 1 if any copy has drifted

The core copy keeps the sources of crates/popfidelity under a standalone Cargo.toml
(no workspace inheritance), so R CMD build ships it inside the source tarball. The
example files land in one folder per example, so the quickstart reads them after an
install without a clone of the repository.
USAGE
}

EXAMPLE_FILES=(
    toy/questions.yaml
    toy/data/survey_cells.csv
    toy/data/model_cells.csv
    toy/expected/population.csv
    ces/questions.yaml
    ces/facets.yaml
    ces/data/survey_cells.csv
    ces/results/ollama-qwen3-vl-2b/model_cells.csv
)

build_core() {
    local target="$1" version
    version="$(workspace_version)"
    mkdir -p "$target"
    cp -R crates/popfidelity/src "$target/src"
    cp crates/popfidelity/README.md "$target/README.md"
    cat > "$target/Cargo.toml" <<TOML
[package]
name = "popfidelity"
version = "$version"
authors = ["Neemias B. da Silva <neemiasbsilva@gmail.com>"]
edition = "2024"
rust-version = "1.85"
license = "Apache-2.0"
publish = false

[lib]
path = "src/lib.rs"
TOML
}

build_examples() {
    local target="$1" file example
    for file in "${EXAMPLE_FILES[@]}"; do
        example="${file%%/*}"
        mkdir -p "$target/$example"
        cp "examples/$file" "$target/$example/$(basename "$file")"
    done
}

check_copy() {
    local built="$1" committed="$2"
    if ! diff -r "$built" "$committed" >/dev/null 2>&1; then
        diff -r "$built" "$committed" || true
        die "$committed has drifted: run scripts/r_sync.sh"
    fi
}

mode="${1:-sync}"
case "$mode" in
    -h|--help|help) usage ;;
    sync)
        rm -rf r/src/rust/core r/inst/extdata python/popfidelity/data
        build_core r/src/rust/core
        build_examples r/inst/extdata
        build_examples python/popfidelity/data
        echo "r/src/rust/core, r/inst/extdata and python/popfidelity/data match the sources at $(workspace_version)"
        ;;
    --check)
        scratch="$(mktemp -d)"
        trap 'rm -rf "$scratch"' EXIT
        build_core "$scratch/core"
        build_examples "$scratch/examples"
        check_copy "$scratch/core" r/src/rust/core
        check_copy "$scratch/examples" r/inst/extdata
        check_copy "$scratch/examples" python/popfidelity/data
        echo "r/src/rust/core, r/inst/extdata and python/popfidelity/data match the sources"
        ;;
    *) echo "Unknown command: $mode" >&2; usage >&2; exit 2 ;;
esac
