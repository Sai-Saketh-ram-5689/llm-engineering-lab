"""Freeze the Phase 3 sample pools (dev / pilot / confirmatory) and verify isolation.

Freezing is idempotent: ``pools.freeze`` records the dataset revision, file hashes and the per-pool index
allocation from the registered seed. This script then verifies that no index appears in two pools, that the
registered sizes are present, and that the confirmatory pools are untouched by any evaluation output.

Usage: uv run python scripts/freeze_pools.py
Writes results/evals/samples/pool_verification.json. Exit 0 only if every check passes.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

KEYS = ("gsm8k", "arc_easy", "boolq", "ifeval")


def main() -> int:
    from llmlab.evals import data, pools
    from llmlab.evals.registry import load_dataset_registry

    reg = load_dataset_registry()
    report: dict[str, object] = {"keys": {}, "problems": []}
    problems: list[str] = []
    for key in KEYS:
        entry = reg[key]
        split = entry["eval_split"]
        rec: dict[str, object] = {"split": split, "revision": entry["revision"]}
        try:
            rows = data.load_split(key, split)
            pools.freeze(key, rows, split, entry["revision"], data.file_sha256s(key, split))
            rec["n_rows"] = len(rows)
            sizes = {}
            for pool, expected in pools.POOL_SIZES.items():
                idx = pools.indices(key, pool)
                sizes[pool] = len(idx)
                if len(idx) != expected:
                    problems.append(f"{key}/{pool}: {len(idx)} indices, expected {expected}")
                if len(set(idx)) != len(idx):
                    problems.append(f"{key}/{pool}: duplicate indices")
            rec["pool_sizes"] = sizes
            overlap = []
            pool_sets = {p: set(pools.indices(key, p)) for p in pools.POOL_SIZES}
            names = list(pool_sets)
            for i, a in enumerate(names):
                for b in names[i + 1:]:
                    shared = pool_sets[a] & pool_sets[b]
                    if shared:
                        overlap.append(f"{a}&{b}: {len(shared)} shared indices")
            rec["within_key_overlap"] = overlap
            problems += [f"{key}: {o}" for o in overlap]
        except Exception as error:  # noqa: BLE001
            rec["error"] = f"{type(error).__name__}: {error}"[:300]
            problems.append(f"{key}: {rec['error']}")
        report["keys"][key] = rec  # type: ignore[index]
    try:
        report["verify_all"] = pools.verify_all()
        cross = pools.find_overlaps(pools.all_entries())
        report["cross_pool_overlaps"] = cross
        problems += [f"cross-pool overlap: {c}" for c in cross]
    except Exception as error:  # noqa: BLE001
        problems.append(f"verify_all: {type(error).__name__}: {error}"[:300])
    report["problems"] = problems
    report["all_ok"] = not problems
    out = ROOT / "results" / "evals" / "samples"
    out.mkdir(parents=True, exist_ok=True)
    (out / "pool_verification.json").write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    print(json.dumps({"all_ok": not problems, "problems": problems[:8],
                      "pool_sizes": {k: v.get("pool_sizes") for k, v in report["keys"].items()}}, indent=1))  # type: ignore[union-attr]
    return 0 if not problems else 1


if __name__ == "__main__":
    sys.exit(main())
