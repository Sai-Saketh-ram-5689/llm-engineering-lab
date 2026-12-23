"""Fetch the four Phase 3 datasets at their pinned revisions (dry run first, disk floor enforced).

Usage: uv run python scripts/fetch_datasets.py [--keys gsm8k,arc_easy,boolq,ifeval] [--min-free-gib 10]
Writes results/evals/dataset_fetch.json. Exit 0 only if every key is present locally afterwards.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))


def free_gib() -> float:
    return round(shutil.disk_usage(ROOT).free / 2**30, 2)


def main() -> int:
    from llmlab.evals import data
    from llmlab.evals.registry import load_dataset_registry

    ap = argparse.ArgumentParser()
    ap.add_argument("--keys", default="gsm8k,arc_easy,boolq,ifeval")
    ap.add_argument("--min-free-gib", type=float, default=10.0)
    args = ap.parse_args()
    reg = load_dataset_registry()
    report: dict[str, object] = {"free_gib_before": free_gib(), "min_free_gib": args.min_free_gib, "datasets": {}}
    ok = True
    for key in args.keys.split(","):
        entry = reg[key]
        rec: dict[str, object] = {"repo_id": entry["repo_id"], "revision": entry["revision"], "split": entry["eval_split"],
                                  "license": entry["license"], "config": entry.get("config")}
        try:
            rec["dry_run"] = data.fetch(key, entry["eval_split"], dry_run=True)
        except Exception as error:  # noqa: BLE001
            rec["dry_run_error"] = f"{type(error).__name__}: {error}"[:300]
        before = free_gib()
        if before - args.min_free_gib <= 0:
            rec["skipped"] = f"free space {before} GiB is at or below the {args.min_free_gib} GiB floor"
            ok = False
            report["datasets"][key] = rec  # type: ignore[index]
            continue
        try:
            rec["fetch"] = data.fetch(key, entry["eval_split"], dry_run=False)
            rows = data.load_split(key, entry["eval_split"])
            rec["n_rows"] = len(rows)
            rec["columns"] = sorted(rows[0].keys()) if rows else []
            rec["file_sha256"] = data.file_sha256s(key, entry["eval_split"])
            rec["ok"] = bool(rows)
        except Exception as error:  # noqa: BLE001
            rec["error"] = f"{type(error).__name__}: {error}"[:300]
            rec["ok"] = False
        rec["free_gib_after"] = free_gib()
        ok = ok and bool(rec.get("ok"))
        report["datasets"][key] = rec  # type: ignore[index]
    report["free_gib_after"] = free_gib()
    report["all_ok"] = ok
    out = ROOT / "results" / "evals"
    out.mkdir(parents=True, exist_ok=True)
    (out / "dataset_fetch.json").write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    print(json.dumps({k: {"ok": v.get("ok"), "n_rows": v.get("n_rows"), "error": v.get("error")}
                      for k, v in report["datasets"].items()}, indent=1))  # type: ignore[union-attr]
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
