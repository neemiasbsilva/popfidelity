from __future__ import annotations

import json
import os
import threading
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any

import pandas as pd

SCHEMA_VERSION = 3


class RecordStore:
    """Raw per-prompt records as JSON lines, one file per run, question and mode, appended and
    resumable.
    """

    def __init__(self, root: str | Path, run: str) -> None:
        self.root = Path(root) / run
        self.run = run
        self._lock = threading.Lock()

    def path(self, question: str, mode: str) -> Path:
        """The JSON-lines file of one question and mode."""
        return self.root / question / f"{mode}.jsonl"

    def manifest_path(self, question: str) -> Path:
        """The manifest describing how one question was elicited."""
        return self.root / question / "manifest.json"

    def append(self, record: Mapping[str, Any]) -> None:
        """Appends one record and flushes it to disk before returning."""
        target = self.path(str(record["question"]), str(record["mode"]))
        line = json.dumps({"schema_version": SCHEMA_VERSION, **record}, ensure_ascii=False)
        with self._lock:
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open("a", encoding="utf-8") as handle:
                handle.write(line + "\n")
                handle.flush()
                os.fsync(handle.fileno())

    def records(self, question: str, mode: str) -> Iterator[dict[str, Any]]:
        """Every stored record of one question and mode, oldest first."""
        target = self.path(question, mode)
        if not target.exists():
            return
        with target.open(encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    yield json.loads(line)

    def latest(self, question: str, mode: str) -> dict[str, dict[str, Any]]:
        """The most recent record of every prompt."""
        return {str(record["prompt_id"]): record for record in self.records(question, mode)}

    def done(self, question: str, mode: str, *, retry_failed: bool = False) -> set[str]:
        """Prompt ids that need no further request."""
        return {
            prompt
            for prompt, record in self.latest(question, mode).items()
            if record.get("status") == "ok"
            or (not retry_failed and record.get("status") == "failed")
        }

    def write_manifest(self, question: str, manifest: Mapping[str, Any]) -> None:
        """Writes the manifest of one question atomically."""
        target = self.manifest_path(question)
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.with_suffix(".json.tmp")
        temporary.write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        temporary.replace(target)


def read_records(path: str | Path) -> pd.DataFrame:
    """Every record under a run directory or in one JSON-lines file, the latest per prompt,
    flattened.
    """
    source = Path(path)
    files = sorted(source.rglob("*.jsonl")) if source.is_dir() else [source]
    latest: dict[tuple[str, str, str], dict[str, Any]] = {}
    for file in files:
        with file.open(encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                record = json.loads(line)
                key = (str(record["question"]), str(record["mode"]), str(record["prompt_id"]))
                latest[key] = record
    rows = []
    for record in latest.values():
        result = record.get("result") or {}
        rows.append(
            {
                "run": record.get("run"),
                "question": record["question"],
                "mode": record["mode"],
                "prompt_id": str(record["prompt_id"]),
                "profile_id": record.get("profile_id"),
                "status": record.get("status"),
                "answer": result.get("answer"),
                "mass": result.get("mass"),
                "shares": result.get("shares"),
                "attempts": record.get("attempt_count"),
            }
        )
    return pd.DataFrame(
        rows,
        columns=[
            "run",
            "question",
            "mode",
            "prompt_id",
            "profile_id",
            "status",
            "answer",
            "mass",
            "shares",
            "attempts",
        ],
    )
