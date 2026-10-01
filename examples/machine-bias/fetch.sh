#!/usr/bin/env bash
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TARGET="$HERE/data/download"
SOURCE="https://osf.io/download/wy56v/"

usage() {
    cat <<'USAGE'
fetch.sh — download and extract the Machine Bias replication package from OSF.

Usage:
  examples/machine-bias/fetch.sh

The archive (349 MB, osf.io/yzect) lands in examples/machine-bias/data/download/,
which git ignores. Its World Values Survey extract stays under the WVS terms.
USAGE
}

case "${1:-fetch}" in
    -h|--help|help) usage ;;
    fetch)
        mkdir -p "$TARGET"
        if [[ ! -f "$TARGET/Machine-Bias-replication.zip" ]]; then
            curl -fL --retry 3 -o "$TARGET/Machine-Bias-replication.zip" "$SOURCE"
        fi
        unzip -q -o "$TARGET/Machine-Bias-replication.zip" -d "$TARGET/extracted"
        echo "extracted the replication package into $TARGET/extracted"
        ;;
    *) echo "Unknown command: $1" >&2; usage >&2; exit 2 ;;
esac
