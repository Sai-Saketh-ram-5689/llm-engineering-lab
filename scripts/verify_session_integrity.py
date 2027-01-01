"""Verify that edits made during the confirmatory sequence did not change the registered implementation.

For every confirmatory run directory it reads the commit recorded in ``manifest.json``.
It then compares the content of every file in the runner's import closure (plus configs,
the sequence script, ``pyproject.toml`` and ``uv.lock``) at the reference commit (the
pre-execution check) and at the run's commit. Changed files are listed with the functions
their diff hunks touch, and with commit times relative to the run start, so a reviewer can
judge whether the change could have affected the run.

The script imports the runner modules to find their closure, which loads torch. Run it only
when no timing experiment is active.

Usage::

    uv run python scripts/verify_session_integrity.py [--reference 3e9de8a] [--out results/confirmatory/session_integrity.json]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUN_PATTERNS = ("*_confirm_batch_scaling_s*", "*oversub_context_2c*", "*kv_cache_2e*")
EXTRA = ["scripts/run_confirmatory_sequence.py", "pyproject.toml", "uv.lock", "configs/models.yaml"]
ENTRY_MODULES = ["llmlab.cli", "llmlab.experiments.perf", "llmlab.confirmatory.batch_scaling",
                 "llmlab.confirmatory.capacity", "llmlab.confirmatory.kv_cache", "llmlab.diagnostics.decode_profile"]

_CLOSURE = r"""
import importlib, json, sys
mods = sys.argv[1:]
for m in mods:
    importlib.import_module(m)
paths = sorted({getattr(sys.modules[m], '__file__', None) for m in list(sys.modules) if m.startswith('llmlab')} - {None})
print(json.dumps(paths))
"""


def git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True).stdout


def blob_sha(commit: str, rel: str) -> str | None:
    proc = subprocess.run(["git", "show", f"{commit}:{rel}"], cwd=ROOT, capture_output=True)
    return hashlib.sha256(proc.stdout).hexdigest() if proc.returncode == 0 else None


def closure() -> list[str]:
    out = subprocess.run([sys.executable, "-c", _CLOSURE, *ENTRY_MODULES], cwd=ROOT, capture_output=True,
                         text=True, check=True).stdout
    files = [Path(p).resolve().relative_to(ROOT).as_posix() for p in json.loads(out.strip().splitlines()[-1])]
    return sorted(set(files))


def touched_functions(a: str, b: str, rel: str) -> list[str]:
    """Function names from the hunk headers of ``git diff a b -- rel`` (git's own function context)."""
    heads = [line.split("@@")[-1].strip() for line in git("diff", "-U0", a, b, "--", rel).splitlines()
             if line.startswith("@@")]
    return sorted(set(h for h in heads if h))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reference", default="3e9de8a")
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "confirmatory" / "session_integrity.json")
    args = ap.parse_args(argv)
    reference = git("rev-parse", args.reference).strip()
    impl = closure()
    configs = sorted({p.relative_to(ROOT).as_posix() for p in (ROOT / "configs" / "experiments").glob("*.yaml")})
    files = sorted(set(impl + EXTRA + configs))
    runs = sorted({p for pat in RUN_PATTERNS for p in (ROOT / "results" / "runs").glob(pat) if p.is_dir()})
    report = {"reference_commit": reference, "implementation_files": files, "entry_modules": ENTRY_MODULES,
              "runs": []}
    all_ok = True
    for run in runs:
        manifest = json.loads((run / "manifest.json").read_text(encoding="utf-8"))
        g = manifest["environment"].get("git", {})
        commit = g.get("commit")
        changed = []
        for rel in files:
            a, b = blob_sha(reference, rel), blob_sha(commit, rel)
            if a != b:
                log = git("log", "--format=%H %cI %s", f"{reference}..{commit}", "--", rel).strip().splitlines()
                changed.append({"file": rel, "sha_reference": a, "sha_run": b,
                                "functions_touched": touched_functions(reference, commit, rel), "commits": log})
        cfg_path = manifest["config"].get("source_path") or manifest["config"].get("path")
        entry = {"run": run.name, "created_at": manifest["created_at"], "commit": commit, "dirty": g.get("dirty"),
                 "config_hash": manifest.get("config_hash"), "config_path": cfg_path,
                 "software": manifest["environment"].get("software"), "changed_files": changed,
                 "registered_implementation_unchanged": not changed}
        all_ok &= entry["registered_implementation_unchanged"]
        report["runs"].append(entry)
    soft = {json.dumps(r["software"], sort_keys=True) for r in report["runs"]}
    report["software_identical_across_runs"] = len(soft) <= 1
    report["all_runs_unchanged"] = all_ok
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    for r in report["runs"]:
        flag = "unchanged" if r["registered_implementation_unchanged"] else \
            f"CHANGED: {[(c['file'], c['functions_touched']) for c in r['changed_files']]}"
        print(f"{r['run']}: commit {r['commit'][:8]} dirty={r['dirty']} -> {flag}")
    print(f"software identical across runs: {report['software_identical_across_runs']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
