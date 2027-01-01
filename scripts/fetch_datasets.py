"""Fetch the Phase 3 dataset splits at their pinned revisions (dry run first, disk floor enforced).

Two groups are fetched:

* each dataset's **evaluation split**, from which the dev / pilot / confirmatory pools are frozen;
* the **attention-backend pool splits** (BoolQ train, ARC-Easy validation), which Phase 2D-F draws from
  precisely so that its items cannot overlap an evaluation pool. The overnight run of 2026-12-23 fetched
  only the first group, so ``attention_numerics collect`` failed at ``load_split("boolq", "train")``
  before any GPU work; both groups are required.

Usage: uv run python scripts/fetch_datasets.py [--keys gsm8k,arc_easy,boolq,ifeval] [--min-free-gib 10]
Writes results/evals/dataset_fetch.json. Exit 0 only if every split is present locally afterwards.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))


# Splits the Phase 2D-F attention-backend pool is drawn from (never an evaluation split).
ATTENTION_POOL_SPLITS = (("boolq", "train"), ("arc_easy", "validation"))


def free_gib() -> float:
    return round(shutil.disk_usage(ROOT).free / 2**30, 2)


def fetch_one(data, entry: dict, key: str, split: str, min_free_gib: float) -> dict:
    rec: dict[str, object] = {"repo_id": entry["repo_id"], "revision": entry["revision"], "split": split,
                              "license": entry["license"], "config": entry.get("config")}
    try:
        rec["dry_run"] = data.fetch(key, split, dry_run=True)
    except Exception as error:  # noqa: BLE001
        rec["dry_run_error"] = f"{type(error).__name__}: {error}"[:300]
    before = free_gib()
    if before - min_free_gib <= 0:
        rec["skipped"] = f"free space {before} GiB is at or below the {min_free_gib} GiB floor"
        rec["ok"] = False
        return rec
    try:
        rec["fetch"] = data.fetch(key, split, dry_run=False)
        rows = data.load_split(key, split)
        rec["n_rows"] = len(rows)
        rec["columns"] = sorted(rows[0].keys()) if rows else []
        rec["file_sha256"] = data.file_sha256s(key, split)
        rec["ok"] = bool(rows)
    except Exception as error:  # noqa: BLE001
        rec["error"] = f"{type(error).__name__}: {error}"[:300]
        rec["ok"] = False
    rec["free_gib_after"] = free_gib()
    return rec


def main() -> int:
    from llmlab.evals import data
    from llmlab.evals.registry import load_dataset_registry

    ap = argparse.ArgumentParser()
    ap.add_argument("--keys", default="gsm8k,arc_easy,boolq,ifeval")
    ap.add_argument("--min-free-gib", type=float, default=10.0)
    ap.add_argument("--skip-attention-splits", action="store_true",
                    help="do not fetch the BoolQ train / ARC-Easy validation splits used by Phase 2D-F")
    args = ap.parse_args()
    reg = load_dataset_registry()
    report: dict[str, object] = {"free_gib_before": free_gib(), "min_free_gib": args.min_free_gib, "datasets": {},
                                 "attention_pool_splits": {}}
    ok = True
    for key in args.keys.split(","):
        entry = reg[key]
        rec = fetch_one(data, entry, key, entry["eval_split"], args.min_free_gib)
        ok = ok and bool(rec.get("ok"))
        report["datasets"][key] = rec  # type: ignore[index]
    if not args.skip_attention_splits:
        for key, split in ATTENTION_POOL_SPLITS:
            rec = fetch_one(data, reg[key], key, split, args.min_free_gib)
            ok = ok and bool(rec.get("ok"))
            report["attention_pool_splits"][f"{key}/{split}"] = rec  # type: ignore[index]
    report["free_gib_after"] = free_gib()
    report["all_ok"] = ok
    out = ROOT / "results" / "evals"
    out.mkdir(parents=True, exist_ok=True)
    (out / "dataset_fetch.json").write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    print(json.dumps({k: {"ok": v.get("ok"), "n_rows": v.get("n_rows"), "error": v.get("error")}
                      for group in ("datasets", "attention_pool_splits")
                      for k, v in report[group].items()}, indent=1))  # type: ignore[union-attr]
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
