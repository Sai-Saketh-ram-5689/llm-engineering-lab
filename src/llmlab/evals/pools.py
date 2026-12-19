"""Non-overlapping sample pools for evaluation work.

Four pools exist, and no item may belong to more than one of them:

==================  ============================================================
dev                 debugging and prompt or extraction development (20 per dataset)
pilot               pilot evaluations (50 per dataset)
confirmatory        reserved for a pre-registered model comparison (300 per dataset);
                    nothing in this lab evaluates it until that protocol is committed
attention_backend   Phase 2D-F numerics. It is drawn only from other splits (BoolQ train,
                    ARC-Easy validation) and excludes any BoolQ passage present in the
                    BoolQ dev, pilot or confirmatory pools.
==================  ============================================================

dev, pilot and confirmatory are consecutive slices of one seeded permutation of a
dataset's evaluation split. The seed is ``SEED + crc32(dataset key)``. If the split has
fewer than ``sum(POOL_SIZES)`` items, allocation fails: the sampling design for that
dataset must then be resolved and documented before evaluation. Each frozen allocation
(``results/evals/samples/<key>.json``) stores:
* the indices and item IDs per pool;
* the seed and the dataset revision;
* the SHA-256 of the source files (from the fetch manifest) and of the rows;
* a content fingerprint per item.

:func:`verify_all` checks every frozen file for overlaps of (dataset, split, index) and
of content fingerprint, and of BoolQ passages for the attention pool.
"""

from __future__ import annotations

import hashlib
import json
import random
import zlib
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from llmlab.paths import RESULTS_DIR

SAMPLES_DIR = RESULTS_DIR / "evals" / "samples"
SEED = 2026121950
POOL_ORDER = ("dev", "pilot", "confirmatory")
POOL_SIZES = {"dev": 20, "pilot": 50, "confirmatory": 300}
FINGERPRINT_FIELDS = ("question", "prompt", "passage", "choices", "ctx", "endings")


class PoolError(ValueError):
    pass


def required_total() -> int:
    return sum(POOL_SIZES.values())


def allocate(key: str, n_total: int, seed: int = SEED) -> dict[str, list[int]]:
    if n_total < required_total():
        raise PoolError(f"{key}: split has {n_total} items, fewer than the {required_total()} needed for "
                        f"{POOL_SIZES}; resolve and document the sampling design before evaluating")
    perm = list(range(n_total))
    random.Random(seed + zlib.crc32(key.encode())).shuffle(perm)
    out, start = {}, 0
    for pool in POOL_ORDER:
        out[pool] = perm[start:start + POOL_SIZES[pool]]
        start += POOL_SIZES[pool]
    return out


def _norm(value: Any) -> Any:
    if isinstance(value, str):
        return " ".join(value.lower().split())
    if isinstance(value, dict):
        return {k: _norm(v) for k, v in sorted(value.items())}
    if isinstance(value, (list, tuple)):
        return [_norm(v) for v in value]
    if hasattr(value, "tolist"):
        return _norm(value.tolist())
    return value


def fingerprint(row: dict[str, Any]) -> str:
    """Content hash of the identifying fields (whitespace and case normalized)."""
    ident = {k: _norm(row[k]) for k in FINGERPRINT_FIELDS if k in row}
    return hashlib.sha256(json.dumps(ident, sort_keys=True, default=str).encode()).hexdigest()[:20]


def passage_hash(text: str) -> str:
    return hashlib.sha256(_norm(text).encode()).hexdigest()[:20]


def rows_digest(rows: list[dict[str, Any]]) -> str:
    h = hashlib.sha256()
    for r in rows:
        h.update(json.dumps(r, sort_keys=True, default=str).encode())
    return h.hexdigest()


def _item_id(key: str, row: dict[str, Any], index: int) -> str:
    for field in ("id", "key", "ind"):
        if field in row and row[field] is not None:
            return f"{key}:{row[field]}"
    return f"{key}:{index}"


def freeze(key: str, rows: list[dict[str, Any]], split: str, revision: str,
           file_sha256: list[str] | None = None, samples_dir: Path = SAMPLES_DIR) -> dict[str, Any]:
    """Create or verify the frozen dev/pilot/confirmatory allocation of one dataset."""
    path = samples_dir / f"{key}.json"
    digest = rows_digest(rows)
    if path.exists():
        saved = json.loads(path.read_text(encoding="utf-8"))
        if (saved["revision"], saved["split"], saved["n_total"], saved["rows_sha256"]) != (
                revision, split, len(rows), digest):
            raise PoolError(f"{key}: data differ from the frozen allocation in {path}")
        return saved
    pools = allocate(key, len(rows))
    saved = {
        "dataset": key, "split": split, "revision": revision, "n_total": len(rows), "rows_sha256": digest,
        "file_sha256": file_sha256 or [], "seed": SEED, "seed_rule": "SEED + crc32(dataset key)",
        "pool_sizes": POOL_SIZES, "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "pools": {pool: [{"index": i, "item_id": _item_id(key, rows[i], i), "fingerprint": fingerprint(rows[i]),
                          **({"passage": passage_hash(rows[i]["passage"])} if "passage" in rows[i] else {})}
                         for i in idx] for pool, idx in pools.items()},
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(saved, indent=1), encoding="utf-8")
    return saved


def indices(key: str, pool: str, samples_dir: Path = SAMPLES_DIR) -> list[int]:
    if pool == "confirmatory":
        raise PoolError("the confirmatory pool is reserved; it is not evaluated before its protocol is committed")
    saved = json.loads((samples_dir / f"{key}.json").read_text(encoding="utf-8"))
    return [e["index"] for e in saved["pools"][pool]]


def write_attention_pool(entries: list[dict[str, Any]], meta: dict[str, Any],
                         samples_dir: Path = SAMPLES_DIR) -> Path:
    """Record the Phase 2D-F items (dataset, split, index, fingerprint, optional passage hash)."""
    path = samples_dir / "attention_backend.json"
    saved = {"pool": "attention_backend", **meta, "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
             "items": entries}
    if path.exists():
        old = json.loads(path.read_text(encoding="utf-8"))
        if [(e["dataset"], e["split"], e["index"]) for e in old["items"]] != \
                [(e["dataset"], e["split"], e["index"]) for e in entries]:
            raise PoolError(f"attention pool differs from the frozen {path}")
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(saved, indent=1), encoding="utf-8")
    return path


def all_entries(samples_dir: Path = SAMPLES_DIR) -> list[dict[str, Any]]:
    """Flatten every frozen pool file into (pool, dataset, split, index, fingerprint, passage) entries."""
    out = []
    for path in sorted(samples_dir.glob("*.json")):
        saved = json.loads(path.read_text(encoding="utf-8"))
        if saved.get("pool") == "attention_backend":
            out += [{"pool": "attention_backend", **e} for e in saved["items"]]
            continue
        for pool, items in saved["pools"].items():
            out += [{"pool": pool, "dataset": saved["dataset"], "split": saved["split"], **e} for e in items]
    return out


def find_overlaps(entries: list[dict[str, Any]]) -> list[str]:
    problems = []
    seen_pos: dict[tuple, str] = {}
    seen_fp: dict[str, str] = {}
    seen_passage: dict[str, str] = {}
    for e in entries:
        pos = (e["dataset"], e["split"], e["index"])
        if pos in seen_pos and seen_pos[pos] != e["pool"]:
            problems.append(f"{pos} in pools {seen_pos[pos]} and {e['pool']}")
        seen_pos.setdefault(pos, e["pool"])
        fp = e.get("fingerprint")
        if fp:
            if fp in seen_fp and seen_fp[fp] != e["pool"]:
                problems.append(f"content {fp} ({e['dataset']}) in pools {seen_fp[fp]} and {e['pool']}")
            seen_fp.setdefault(fp, e["pool"])
        ph = e.get("passage")
        if ph:
            if ph in seen_passage and seen_passage[ph] != e["pool"] and "attention_backend" in (seen_passage[ph],
                                                                                                  e["pool"]):
                problems.append(f"passage {ph} in pools {seen_passage[ph]} and {e['pool']}")
            seen_passage.setdefault(ph, e["pool"])
    return problems


def verify_all(samples_dir: Path = SAMPLES_DIR) -> dict[str, Any]:
    entries = all_entries(samples_dir)
    problems = find_overlaps(entries)
    counts: dict[str, dict[str, int]] = {}
    for e in entries:
        counts.setdefault(e["dataset"], {}).setdefault(e["pool"], 0)
        counts[e["dataset"]][e["pool"]] += 1
    report = {"n_entries": len(entries), "counts": counts, "overlaps": problems, "ok": not problems}
    if problems:
        raise PoolError(f"{len(problems)} pool overlaps, e.g. {problems[:3]}")
    return report


def eval_pool_passages(samples_dir: Path = SAMPLES_DIR, key: str = "boolq") -> set[str]:
    path = samples_dir / f"{key}.json"
    if not path.exists():
        raise PoolError(f"{key} pools must be frozen before the attention pool is built")
    saved = json.loads(path.read_text(encoding="utf-8"))
    return {e["passage"] for items in saved["pools"].values() for e in items if "passage" in e}
