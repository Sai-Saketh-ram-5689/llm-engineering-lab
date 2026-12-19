"""Fetch and read benchmark files at the revisions pinned in ``configs/datasets.yaml``.

Files are downloaded with ``huggingface_hub`` into the standard Hugging Face cache
(nothing is committed to the repository). Every fetch appends one line per
file to ``results/evals/datasets_manifest.jsonl``: repo, revision, path, size,
SHA-256 and row count. The manifest is committed as the record of exactly which bytes
were evaluated.

Parquet files need ``pyarrow`` (optional ``evals`` dependency group). JSONL files
(IFEval) need nothing extra.
"""

from __future__ import annotations

import hashlib
import json
import random
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from llmlab.evals.registry import load_dataset_registry
from llmlab.paths import RESULTS_DIR

MANIFEST = RESULTS_DIR / "evals" / "datasets_manifest.jsonl"
DATA_SUFFIXES = (".parquet", ".jsonl", ".json")


def select_files(files: list[str], config: str, split: str) -> list[str]:
    """Data files for one (config, split) from a repository file listing.

    Rules: keep data files whose basename starts with the split name (``test-0000…``,
    ``validation-…``). If a directory equal to the config name exists, only files under it
    count. A repository with a single data file (IFEval) returns that file.
    """
    data = [f for f in files if f.endswith(DATA_SUFFIXES) and not Path(f).name.startswith(".")]
    if config and config != "default" and any(Path(f).parts[0] == config for f in data if len(Path(f).parts) > 1):
        data = [f for f in data if Path(f).parts[0] == config]
    chosen = [f for f in data if Path(f).name.split("-")[0].split(".")[0] == split]
    if not chosen and len(data) == 1:
        chosen = data
    return sorted(chosen)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_rows(path: Path) -> list[dict[str, Any]]:
    if path.suffix == ".parquet":
        import pandas as pd

        try:
            frame = pd.read_parquet(path)
        except ImportError as error:
            raise ImportError("reading parquet needs pyarrow: uv sync --group evals") from error
        return frame.to_dict(orient="records")
    if path.suffix == ".jsonl":
        return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]
    data = json.loads(path.read_text(encoding="utf-8"))
    return data if isinstance(data, list) else data["data"]


def fetch(key: str, split: str | None = None, dry_run: bool = False) -> dict[str, Any]:
    """Download the files for ``key``/``split`` at the pinned revision; return paths and rows count."""
    from huggingface_hub import HfApi, hf_hub_download

    entry = load_dataset_registry()[key]
    split = split or entry["eval_split"]
    if entry.get("gated"):
        raise PermissionError(f"{key} is gated; gated datasets are not downloaded in this lab")
    api = HfApi()
    files = api.list_repo_files(entry["repo_id"], repo_type="dataset", revision=entry["revision"])
    chosen = select_files(files, entry["config"], split)
    if not chosen:
        raise FileNotFoundError(f"no data files for {key} config={entry['config']} split={split}")
    info = api.dataset_info(entry["repo_id"], revision=entry["revision"], files_metadata=True)
    sizes = {s.rfilename: s.size for s in (info.siblings or [])}
    plan = {"key": key, "split": split, "repo_id": entry["repo_id"], "revision": entry["revision"],
            "files": [{"path": f, "size_bytes": sizes.get(f)} for f in chosen]}
    if dry_run:
        return plan
    paths = []
    MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    total_rows = 0
    for f in chosen:
        local = Path(hf_hub_download(entry["repo_id"], f, repo_type="dataset", revision=entry["revision"]))
        rows = len(read_rows(local)) if local.suffix != ".parquet" or _has_pyarrow() else None
        total_rows += rows or 0
        record = {"fetched_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "key": key,
                  "split": split, "repo_id": entry["repo_id"], "revision": entry["revision"], "path": f,
                  "size_bytes": local.stat().st_size, "sha256": _sha256(local), "rows": rows,
                  "license": entry["license"]}
        with MANIFEST.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record) + "\n")
        paths.append(str(local))
    return {**plan, "local_paths": paths, "rows": total_rows}


def _has_pyarrow() -> bool:
    import importlib.util

    return importlib.util.find_spec("pyarrow") is not None


def load_split(key: str, split: str | None = None) -> list[dict[str, Any]]:
    """Rows of an already-fetched split (offline: reads the pinned files from the HF cache)."""
    from huggingface_hub import hf_hub_download

    entry = load_dataset_registry()[key]
    split = split or entry["eval_split"]
    recorded = [json.loads(x) for x in MANIFEST.read_text(encoding="utf-8").splitlines()] if MANIFEST.exists() else []
    files = sorted({r["path"] for r in recorded if r["key"] == key and r["split"] == split
                    and r["revision"] == entry["revision"]})
    if not files:
        raise FileNotFoundError(f"{key}/{split} not fetched yet: run `python -m llmlab.evals.data fetch {key} {split}`")
    rows: list[dict[str, Any]] = []
    for f in files:
        local = Path(hf_hub_download(entry["repo_id"], f, repo_type="dataset", revision=entry["revision"],
                                     local_files_only=True))
        expected = next(r["sha256"] for r in reversed(recorded) if r["path"] == f and r["key"] == key)
        if _sha256(local) != expected:
            raise ValueError(f"{key}/{f}: SHA-256 differs from the manifest")
        rows.extend(read_rows(local))
    return rows


def file_sha256s(key: str, split: str) -> list[str]:
    """SHA-256 of the fetched files for ``key``/``split`` at the pinned revision (from the manifest)."""
    entry = load_dataset_registry()[key]
    if not MANIFEST.exists():
        return []
    recorded = [json.loads(x) for x in MANIFEST.read_text(encoding="utf-8").splitlines() if x.strip()]
    latest = {r["path"]: r["sha256"] for r in recorded
              if r["key"] == key and r["split"] == split and r["revision"] == entry["revision"]}
    return [f"{path}:{sha}" for path, sha in sorted(latest.items())]


def sample_indices(n_total: int, n: int, seed: int, exclude: set[int] | None = None) -> list[int]:
    """Seeded sample without replacement, sorted, optionally excluding indices."""
    pool = [i for i in range(n_total) if not exclude or i not in exclude]
    if n > len(pool):
        raise ValueError(f"cannot sample {n} from {len(pool)}")
    return sorted(random.Random(seed).sample(pool, n))


def main(argv: list[str] | None = None) -> int:
    import argparse

    ap = argparse.ArgumentParser(description="Fetch pinned benchmark files")
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fetch")
    f.add_argument("key")
    f.add_argument("split", nargs="?")
    f.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)
    print(json.dumps(fetch(args.key, args.split, args.dry_run), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
