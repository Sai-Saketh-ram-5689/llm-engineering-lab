"""Registry of run directories that must never be resumed or analysed.

The registry lives outside the run directories (``results/runs/quarantine.json``), so quarantining a
run does not modify any of its files. Quarantined runs stay on disk as evidence.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def registry_path() -> Path:
    return Path(os.environ.get("LLMLAB_QUARANTINE_FILE", ROOT / "results" / "runs" / "quarantine.json"))


def load() -> dict[str, dict]:
    try:
        return json.loads(registry_path().read_text(encoding="utf-8")).get("quarantined", {})
    except (OSError, ValueError):
        return {}


def reason(run_dir: Path | str) -> str | None:
    entry = load().get(Path(run_dir).name)
    return None if entry is None else str(entry.get("reason", "quarantined"))


def is_quarantined(run_dir: Path | str) -> bool:
    return Path(run_dir).name in load()


def assert_usable(run_dir: Path | str, purpose: str) -> None:
    why = reason(run_dir)
    if why is not None:
        raise RuntimeError(f"{Path(run_dir).name} is quarantined and cannot be used for {purpose}: {why}")
