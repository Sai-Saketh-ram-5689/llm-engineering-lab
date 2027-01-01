"""Append-only experiment tracking with resume support.

Layout of one run (``results/runs/<run_id>/``)::

    manifest.json     immutable: config, config hash, environment at creation
    trials.jsonl      append-only raw records (success, oom, error)
    telemetry.csv     raw telemetry samples (append-only)
    status.json       mutable lifecycle log (created/running/interrupted/...)
    run.log           structured JSON log lines
    derived/          regenerable summaries (safe to delete and rebuild)

Raw files are never rewritten. ``manifest.json`` is created with exclusive
mode, so it cannot be overwritten, and trials are only ever appended and
fsynced. Everything in ``derived/`` is reproducible from the raw files with
``llmlab summarize``.
"""

from __future__ import annotations

import hashlib
import json
import os
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from llmlab.paths import RUNS_DIR

RAW_FILES = ("manifest.json", "trials.jsonl", "telemetry.csv")
# Deterministic outcomes are not retried on resume; ``error`` is.
COMPLETED_STATUSES = ("success", "oom", "timeout", "skipped_preflight")


def canonical_json(obj: Any) -> str:
    """Deterministic JSON used for hashing."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str)


def stable_hash(obj: Any, length: int = 16) -> str:
    """Short SHA-256 of the canonical JSON form of ``obj``."""
    return hashlib.sha256(canonical_json(obj).encode("utf-8")).hexdigest()[:length]


def sha256_file(path: Path) -> str:
    """Full SHA-256 hex digest of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def utc_now() -> str:
    """ISO-8601 UTC timestamp with milliseconds."""
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


class RunStoreError(RuntimeError):
    """Raised on attempts to violate run immutability or resume rules."""


class RunStore:
    """Handle to one experiment run directory."""

    def __init__(self, run_dir: Path) -> None:
        self.run_dir = Path(run_dir)
        self.manifest_path = self.run_dir / "manifest.json"
        self.trials_path = self.run_dir / "trials.jsonl"
        self.telemetry_path = self.run_dir / "telemetry.csv"
        self.status_path = self.run_dir / "status.json"
        self.log_path = self.run_dir / "run.log"
        self.derived_dir = self.run_dir / "derived"

    # ------------------------------------------------------------------ create
    @classmethod
    def create(
        cls,
        name: str,
        config: dict[str, Any],
        environment: dict[str, Any],
        runs_dir: Path = RUNS_DIR,
        experiment_type: str = "unspecified",
    ) -> "RunStore":
        """Create a new run directory with an immutable manifest."""
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        safe_name = "".join(ch if ch.isalnum() or ch in "-_" else "-" for ch in name)
        run_id = f"{stamp}_{safe_name}_{uuid.uuid4().hex[:6]}"
        run_dir = runs_dir / run_id
        run_dir.mkdir(parents=True, exist_ok=False)
        store = cls(run_dir)
        manifest = {
            "run_id": run_id,
            "experiment_type": experiment_type,
            "created_at": utc_now(),
            "config": config,
            "config_hash": stable_hash(config, 64),
            "environment": environment,
            "schema_version": 1,
        }
        with store.manifest_path.open("x", encoding="utf-8") as handle:
            json.dump(manifest, handle, indent=2, default=str)
        store.trials_path.touch(exist_ok=False)
        store._write_status({"status": "created", "history": [], "sessions": []})
        return store

    @classmethod
    def open(cls, run_dir: Path, expected_config: dict[str, Any] | None = None) -> "RunStore":
        """Open an existing run for resuming; verifies the config hash."""
        from llmlab.quarantine import reason

        why = reason(run_dir)
        if why is not None:
            raise RunStoreError(f"{Path(run_dir).name} is quarantined and cannot be resumed: {why}")
        store = cls(run_dir)
        if not store.manifest_path.exists():
            raise RunStoreError(f"{run_dir} has no manifest.json")
        if expected_config is not None:
            recorded = store.manifest()["config_hash"]
            if recorded != stable_hash(expected_config, 64):
                raise RunStoreError(
                    "Config differs from the run's manifest; refusing to resume. "
                    "Start a new run instead."
                )
        return store

    # ------------------------------------------------------------------ read
    def manifest(self) -> dict[str, Any]:
        """The immutable manifest."""
        with self.manifest_path.open(encoding="utf-8") as handle:
            return json.load(handle)

    def trials(self) -> list[dict[str, Any]]:
        """All raw trial records in append order (tolerates a torn last line)."""
        records: list[dict[str, Any]] = []
        if not self.trials_path.exists():
            return records
        with self.trials_path.open(encoding="utf-8") as handle:
            for line_no, line in enumerate(handle, start=1):
                line = line.strip()
                if not line:
                    continue
                try:
                    records.append(json.loads(line))
                except json.JSONDecodeError:
                    # A crash mid-write can truncate the final line. Keep it
                    # on disk as evidence, but skip it here.
                    self.log("warning", "skipping unparsable trial line", line=line_no)
        return records

    def completed_keys(self, statuses: tuple[str, ...] = COMPLETED_STATUSES) -> set[str]:
        """Trial keys whose recorded outcome counts as done for resume."""
        return {r["trial_key"] for r in self.trials() if r.get("status") in statuses}

    def status(self) -> dict[str, Any]:
        """Mutable lifecycle status."""
        with self.status_path.open(encoding="utf-8") as handle:
            return json.load(handle)

    # ------------------------------------------------------------------ write
    def append_trial(self, record: dict[str, Any]) -> None:
        """Append one raw record durably (flush + fsync)."""
        if "trial_key" not in record or "status" not in record:
            raise RunStoreError("trial records need 'trial_key' and 'status'")
        record = {**record, "recorded_at": utc_now()}
        line = json.dumps(record, default=str, ensure_ascii=False)
        with self.trials_path.open("a", encoding="utf-8") as handle:
            handle.write(line + "\n")
            handle.flush()
            os.fsync(handle.fileno())

    def _write_status(self, payload: dict[str, Any]) -> None:
        tmp = self.status_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
        os.replace(tmp, self.status_path)

    def set_status(self, status: str, **details: Any) -> None:
        """Update lifecycle status and append it to the history."""
        payload = self.status()
        payload["status"] = status
        payload["history"].append({"status": status, "at": utc_now(), **details})
        self._write_status(payload)

    def start_session(self, environment: dict[str, Any]) -> None:
        """Record a (re)start, including environment drift since creation."""
        payload = self.status()
        original = self.manifest()["environment"].get("git", {}).get("commit")
        current = environment.get("git", {}).get("commit")
        payload["sessions"].append(
            {
                "started_at": utc_now(),
                "git_commit": current,
                "git_commit_changed": original is not None and current != original,
                "software": environment.get("software"),
            }
        )
        self._write_status(payload)

    def log(self, level: str, message: str, **fields: Any) -> None:
        """Append a structured JSON log line."""
        entry = {"at": utc_now(), "level": level, "message": message, **fields}
        with self.log_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(entry, default=str) + "\n")

    def write_derived(self, filename: str, content: str) -> Path:
        """Write a regenerable derived artefact under ``derived/``."""
        self.derived_dir.mkdir(exist_ok=True)
        path = self.derived_dir / filename
        path.write_text(content, encoding="utf-8")
        return path

    def raw_checksums(self) -> dict[str, str]:
        """SHA-256 of each raw file present (for integrity reports)."""
        return {
            name: sha256_file(self.run_dir / name)
            for name in RAW_FILES
            if (self.run_dir / name).exists()
        }
