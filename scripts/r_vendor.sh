#!/usr/bin/env bash
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"

usage() {
    cat <<'USAGE'
r_vendor.sh — vendor the R package's Rust crates for an offline CRAN build.

Usage:
  scripts/r_vendor.sh          write r/src/rust/vendor.tar.xz, vendor-config.toml and r/inst/AUTHORS
  scripts/r_vendor.sh clean    remove them again

Without NOT_CRAN, tools/config.R builds offline with two jobs from the tarball.
The three files are release artifacts and stay out of git.
USAGE
}

write_authors() {
    cargo metadata --format-version 1 --locked --manifest-path r/src/rust/Cargo.toml |
        python3 -c '
import json, sys
packages = sorted(json.load(sys.stdin)["packages"], key=lambda package: package["name"])
print("The Rust code compiled into the popfidelity R package comes from these crates.")
print("Each line gives the crate, its version, its authors and its licence.")
print()
for package in packages:
    listed = ", ".join(author.split(" <")[0] for author in package.get("authors") or [])
    authors = listed or "the contributors at " + (package.get("repository") or "crates.io")
    licence = package.get("license") or "unlisted"
    print("{} {}: {} ({})".format(package["name"], package["version"], authors, licence))
' > r/inst/AUTHORS
}

mode="${1:-vendor}"
case "$mode" in
    -h|--help|help) usage ;;
    vendor)
        require_cargo
        rm -rf r/src/rust/vendor r/src/rust/vendor.tar.xz
        (cd r/src/rust && cargo vendor --locked vendor > vendor-config.toml)
        (cd r/src/rust && tar -cJ --no-xattrs -f vendor.tar.xz vendor)
        rm -rf r/src/rust/vendor
        write_authors
        echo "wrote r/src/rust/vendor.tar.xz ($(du -h r/src/rust/vendor.tar.xz | cut -f1)), vendor-config.toml and r/inst/AUTHORS"
        ;;
    clean)
        rm -rf r/src/rust/vendor r/src/rust/vendor.tar.xz r/src/rust/vendor-config.toml r/inst/AUTHORS
        echo "removed the vendored crates"
        ;;
    *) echo "Unknown command: $mode" >&2; usage >&2; exit 2 ;;
esac
