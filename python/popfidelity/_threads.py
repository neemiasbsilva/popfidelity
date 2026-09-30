from __future__ import annotations

import os

ENVIRONMENT = "POPFIDELITY_THREADS"


def resolve(threads: int | None) -> int:
    if threads is not None:
        return max(threads, 0)
    configured = os.environ.get(ENVIRONMENT, "").strip()
    return int(configured) if configured.isdigit() else 0
