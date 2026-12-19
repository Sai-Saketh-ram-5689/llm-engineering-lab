"""Code provenance for a running experiment.

A run manifest that stores only ``HEAD`` and a dirty flag cannot reproduce uncommitted
code. :func:`code_state` records more:
* the commit;
* every modified or untracked path under ``src/``, ``configs/`` and ``scripts/``;
* the SHA-256 of the uncommitted diff of tracked files (``git diff HEAD``), with the
  diff text itself saved next to the run;
* the SHA-256 of every ``llmlab`` module file loaded in the current process.

Together these allow exact reconstruction, or exact detection of a mismatch.
"""

from __future__ import annotations

import hashlib
import subprocess
import sys
from pathlib import Path
from typing import Any

from llmlab.paths import ROOT

WATCHED = ("src", "configs", "scripts", "pyproject.toml", "uv.lock")


def _git(*args: str) -> str | None:
    try:
        return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True,
                              timeout=30).stdout
    except (OSError, subprocess.SubprocessError):
        return None


def _sha(path: Path) -> str | None:
    try:
        return hashlib.sha256(path.read_bytes()).hexdigest()
    except OSError:
        return None


def loaded_module_hashes(prefix: str = "llmlab") -> dict[str, str | None]:
    out = {}
    for name, mod in sorted(sys.modules.items()):
        if (name == prefix or name.startswith(prefix + ".")) and getattr(mod, "__file__", None):
            path = Path(mod.__file__).resolve()
            try:
                rel = path.relative_to(ROOT).as_posix()
            except ValueError:
                rel = str(path)
            out[rel] = _sha(path)
    return out


def code_state(save_diff_to: Path | None = None) -> dict[str, Any]:
    status = _git("status", "--porcelain", "--", *WATCHED) or ""
    diff = _git("diff", "HEAD", "--", *WATCHED) or ""
    state = {
        "commit": (_git("rev-parse", "HEAD") or "").strip() or None,
        "modified_or_untracked": [line[3:] for line in status.splitlines() if line.strip()],
        "uncommitted_diff_sha256": hashlib.sha256(diff.encode()).hexdigest() if diff else None,
        "untracked_file_sha256": {},
        "loaded_modules_sha256": loaded_module_hashes(),
    }
    for line in status.splitlines():
        if line.startswith("??"):
            p = ROOT / line[3:].strip()
            if p.is_file():
                state["untracked_file_sha256"][line[3:].strip()] = _sha(p)
    if diff and save_diff_to is not None:
        save_diff_to.parent.mkdir(parents=True, exist_ok=True)
        save_diff_to.write_text(diff, encoding="utf-8")
        state["uncommitted_diff_file"] = str(save_diff_to)
    return state
