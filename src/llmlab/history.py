"""Integrity protection for historical (pre-framework) results.

``results/HISTORICAL_CHECKSUMS.sha256`` records the SHA-256 of every result
file that existed at commit 503d446. The legacy scripts write to fixed
filenames, and one historical file was already overwritten that way (see
docs/repository_audit.md). Checksums make any further silent modification
detectable. ``tests/test_historical_integrity.py`` runs the check in CI.
"""

from __future__ import annotations

import hashlib
import subprocess
from pathlib import Path

from llmlab.paths import HISTORICAL_CHECKSUMS, ROOT

TEXT_SUFFIXES = {".csv", ".jsonl", ".json", ".md", ".txt"}


def content_sha256(path: Path) -> str:
    """SHA-256 that is stable across git line-ending conversion.

    Text files are hashed after normalising CRLF to LF, so a Windows checkout
    with ``core.autocrlf=true`` and a Linux CI checkout give the same digest.
    """
    data = path.read_bytes()
    if path.suffix.lower() in TEXT_SUFFIXES:
        data = data.replace(b"\r\n", b"\n")
    return hashlib.sha256(data).hexdigest()


def build_checksums(
    directories: tuple[str, ...] = ("results", "datasets"), root: Path = ROOT
) -> dict[str, str]:
    """Checksums of git-tracked files in ``directories``.

    Only tracked files are included, so a fresh clone (CI) can verify every
    entry. Framework run output under ``results/runs/`` is excluded.
    """
    listing = subprocess.run(
        ["git", "ls-files", "--", *directories],
        cwd=root,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.splitlines()
    out: dict[str, str] = {}
    for rel in sorted(listing):
        if rel.startswith("results/runs/") or root / rel == HISTORICAL_CHECKSUMS:
            continue
        out[rel] = content_sha256(root / rel)
    return out


def read_checksums(path: Path = HISTORICAL_CHECKSUMS) -> dict[str, str]:
    """Parse a ``sha256sum``-format file into {relative_path: digest}."""
    entries: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        digest, rel = line.split(maxsplit=1)
        entries[rel.lstrip("*")] = digest
    return entries


def verify_checksums(path: Path = HISTORICAL_CHECKSUMS, root: Path = ROOT) -> list[str]:
    """Return a list of problems (missing or modified files); empty means intact."""
    problems = []
    for rel, digest in read_checksums(path).items():
        target = root / rel
        if not target.exists():
            problems.append(f"{rel}: missing")
        elif content_sha256(target) != digest:
            problems.append(f"{rel}: content changed")
    return problems
