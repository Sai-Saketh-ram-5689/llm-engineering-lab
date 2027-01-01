"""Freeze the Phase 3 sample pools (dev / pilot / confirmatory) and verify them structurally.

Freezing is idempotent: ``pools.freeze`` records the dataset revision, file checksums and the per-pool
index allocation from the registered seed, and refuses to overwrite an allocation whose source data has
changed. Verification is **structural**: it reads the frozen manifests directly through
``pools.verify_structure`` and never calls the evaluation-facing ``pools.indices``, so the reserved
confirmatory pool is counted, digested and checked for overlap without any confirmatory item being handed
to an evaluation runner.

Checked here:

* the registered sizes (dev 20, pilot 50, confirmatory 300) and the reserved state of the confirmatory pool;
* duplicate indices or item IDs, indices outside the split, a content fingerprint on every item;
* index and content disjointness within and across datasets, and BoolQ passage disjointness against the
  separate attention-backend pool;
* the recorded seed, seed rule, split, revision and file checksums against ``results/evals/dataset_fetch.json``;
* that no recorded pilot or dev evaluation consumed a confirmatory item.

Existing frozen allocations are never regenerated to make a check pass: a mismatch is a failure.

Usage: uv run python scripts/freeze_pools.py [--no-freeze]
Writes results/evals/pool_verification.json (outside the manifest directory, so the manifest glob stays
clean). Exit 0 only if every check passes.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

KEYS = ("gsm8k", "arc_easy", "boolq", "ifeval")
OUT_PATH = ROOT / "results" / "evals" / "pool_verification.json"
FETCH_PATH = ROOT / "results" / "evals" / "dataset_fetch.json"
PILOT_DIR = ROOT / "results" / "evals" / "pilot"


def expected_from_fetch() -> dict[str, dict]:
    """Revision, split, row count and file checksums as recorded by scripts/fetch_datasets.py."""
    if not FETCH_PATH.exists():
        return {}
    fetched = json.loads(FETCH_PATH.read_text(encoding="utf-8")).get("datasets", {})
    out = {}
    for key, rec in fetched.items():
        if not rec.get("ok"):
            continue
        out[key] = {"revision": rec.get("revision"), "split": rec.get("split"),
                    "n_total": rec.get("n_rows"), "file_sha256": rec.get("file_sha256")}
    return out


def confirmatory_consumption(pools) -> tuple[dict[str, int], list[str]]:
    """Count any recorded evaluation item that falls in a reserved confirmatory pool."""
    counts: dict[str, int] = {}
    problems: list[str] = []
    for run_dir in sorted(PILOT_DIR.glob("*")) if PILOT_DIR.exists() else []:
        for path in sorted(run_dir.glob("*.jsonl")):
            key = path.stem
            if key not in KEYS:
                continue
            try:
                ids = [json.loads(x)["item_id"] for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]
                n = pools.reserved_overlap(key, ids)
            except Exception as error:  # noqa: BLE001
                problems.append(f"{run_dir.name}/{path.name}: {type(error).__name__}: {error}"[:200])
                continue
            counts[f"{run_dir.name}/{key}"] = n
            if n:
                problems.append(f"{run_dir.name}/{key}: {n} confirmatory items were evaluated")
    return counts, problems


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--no-freeze", action="store_true",
                    help="verify the existing manifests only; do not create a missing allocation")
    args = ap.parse_args(argv)

    from llmlab.evals import data, pools
    from llmlab.evals.registry import load_dataset_registry

    reg = load_dataset_registry()
    freeze_errors: list[str] = []
    froze: dict[str, str] = {}
    if not args.no_freeze:
        for key in KEYS:
            entry = reg[key]
            split = entry["eval_split"]
            try:
                existed = (pools.SAMPLES_DIR / f"{key}.json").exists()
                rows = data.load_split(key, split)
                pools.freeze(key, rows, split, entry["revision"], data.file_sha256s(key, split))
                froze[key] = "already frozen" if existed else "created"
            except Exception as error:  # noqa: BLE001
                freeze_errors.append(f"{key}: {type(error).__name__}: {error}"[:300])

    report = pools.verify_structure(KEYS, expected=expected_from_fetch())
    report["freeze"] = froze
    problems = list(report["problems"]) + freeze_errors
    consumed, consumption_problems = confirmatory_consumption(pools)
    report["confirmatory_items_evaluated"] = consumed
    problems += consumption_problems
    report["problems"] = problems
    report["all_ok"] = not problems
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    print(json.dumps({
        "all_ok": report["all_ok"],
        "problems": problems[:8],
        "pool_counts": {k: v.get("pool_counts") for k, v in report["datasets"].items()},
        "attention_backend": report["attention_backend"],
        "files_ignored": report["files_ignored"],
    }, indent=1, default=str))
    return 0 if report["all_ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
