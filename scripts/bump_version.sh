#!/usr/bin/env bash
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"

usage() {
    cat <<'USAGE'
bump_version.sh — set one version across the Rust crates, the Python package and the R package.

Usage:
  scripts/bump_version.sh X.Y.Z

Rewrites Cargo.toml, r/DESCRIPTION, r/src/rust/Cargo.toml and CITATION.cff, resyncs
the core copy in the R package and refreshes both lock files offline. Add the
CHANGELOG section by hand.
USAGE
}

version="${1:-}"
case "$version" in
    -h|--help|help|"") usage ;;
    *)
        [[ "$version" =~ ^[0-9]+\.[0-9]+\.[0-9]+$ ]] || die "expected a version such as 0.2.0, got $version"
        require_cargo
        export POPFIDELITY_VERSION="$version"
        perl -0pi -e 's/^version = "[^"]+"/version = "$ENV{POPFIDELITY_VERSION}"/m' Cargo.toml r/src/rust/Cargo.toml
        perl -pi -e 's/^(popfidelity = \{ path = "crates\/popfidelity", version = )"[^"]+"/$1"$ENV{POPFIDELITY_VERSION}"/' Cargo.toml
        perl -pi -e 's/^Version: .*/Version: $ENV{POPFIDELITY_VERSION}/' r/DESCRIPTION
        perl -pi -e 's/^version: .*/version: "$ENV{POPFIDELITY_VERSION}"/' CITATION.cff
        scripts/r_sync.sh
        cargo update --workspace --offline
        cargo update --manifest-path r/src/rust/Cargo.toml -p popfidelity -p popfidelityr --offline
        echo "version $version set; add its CHANGELOG section"
        ;;
esac
