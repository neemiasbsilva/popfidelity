#!/usr/bin/env bash

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

die() {
    echo "ERROR: $*" >&2
    exit 1
}

require_uv() {
    command -v uv >/dev/null 2>&1 || die "uv is required: https://docs.astral.sh/uv/"
}

require_cargo() {
    command -v cargo >/dev/null 2>&1 || die "cargo is required: https://rustup.rs/"
}

require_rscript() {
    command -v Rscript >/dev/null 2>&1 || die "Rscript is required: https://cloud.r-project.org/"
}

workspace_version() {
    sed -n 's/^version = "\(.*\)"$/\1/p' "$REPO_ROOT/Cargo.toml" | head -n 1
}
