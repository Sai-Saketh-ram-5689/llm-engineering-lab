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
from typing import Any, Iterable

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
    """Item indices of an *evaluable* pool, for evaluation runners.

    The confirmatory pool is reserved: this function never returns it. Structural checks that must
    count or compare confirmatory items without handing them to a runner use :func:`verify_structure`,
    which reads the frozen manifest directly and returns counts and digests only.
    """
    if pool == "confirmatory":
        raise PoolError("the confirmatory pool is reserved; it is not evaluated before its protocol is committed")
    saved = json.loads((samples_dir / f"{key}.json").read_text(encoding="utf-8"))
    return [e["index"] for e in saved["pools"][pool]]


# ------------------------------------------------------------------ structural verification
def is_manifest(obj: Any) -> bool:
    """A frozen allocation manifest: dataset manifest (``pools``) or the attention-backend pool."""
    if not isinstance(obj, dict):
        return False
    if obj.get("pool") == "attention_backend":
        return isinstance(obj.get("items"), list)
    return isinstance(obj.get("pools"), dict) and isinstance(obj.get("dataset"), str)


def iter_manifests(samples_dir: Path = SAMPLES_DIR) -> tuple[list[tuple[Path, dict]], list[str]]:
    """Every frozen manifest in the samples directory, plus the names of files that are not manifests.

    Only manifests are returned. A file that is *named* after a dataset key but is not a manifest is an
    error (a frozen allocation would otherwise be silently skipped); anything else is reported as ignored,
    so a report or scratch file dropped in the directory cannot break an evaluation run.
    """
    found: list[tuple[Path, dict]] = []
    ignored: list[str] = []
    for path in sorted(samples_dir.glob("*.json")) if samples_dir.exists() else []:
        try:
            obj = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as error:
            raise PoolError(f"{path.name}: unreadable pool file ({type(error).__name__})") from error
        if is_manifest(obj):
            found.append((path, obj))
        elif isinstance(obj, dict) and ("dataset" in obj or "pools" in obj or "pool" in obj):
            raise PoolError(f"{path.name}: looks like a pool manifest but has no usable allocation")
        else:
            ignored.append(path.name)
    return found, ignored


def manifest(key: str, samples_dir: Path = SAMPLES_DIR) -> dict[str, Any]:
    path = samples_dir / f"{key}.json"
    if not path.exists():
        raise PoolError(f"{key}: no frozen allocation at {path}")
    obj = json.loads(path.read_text(encoding="utf-8"))
    if not is_manifest(obj) or obj.get("dataset") != key:
        raise PoolError(f"{path.name}: not a frozen allocation manifest for {key}")
    return obj


def pool_counts(key: str, samples_dir: Path = SAMPLES_DIR) -> dict[str, int]:
    """Item count per pool, confirmatory included. Counts only; no indices or content leave this call."""
    return {pool: len(items) for pool, items in manifest(key, samples_dir)["pools"].items()}


def pool_digest(key: str, pool: str, samples_dir: Path = SAMPLES_DIR) -> str:
    """Order-independent digest of a pool's (index, item_id) set, so tampering is detectable.

    Safe for the reserved confirmatory pool: a digest identifies nothing that can be evaluated.
    """
    items = manifest(key, samples_dir)["pools"][pool]
    joined = "|".join(sorted(f"{e['index']}:{e['item_id']}" for e in items))
    return hashlib.sha256(joined.encode()).hexdigest()[:20]


def reserved_overlap(key: str, item_ids: Iterable[str], samples_dir: Path = SAMPLES_DIR) -> int:
    """How many of ``item_ids`` fall in the reserved confirmatory pool. Returns a count, never the items."""
    reserved = {e["item_id"] for e in manifest(key, samples_dir)["pools"]["confirmatory"]}
    return sum(1 for i in item_ids if i in reserved)


def verify_structure(keys: Iterable[str] = ("gsm8k", "arc_easy", "boolq", "ifeval"),
                     samples_dir: Path = SAMPLES_DIR,
                     expected: dict[str, dict[str, Any]] | None = None) -> dict[str, Any]:
    """Validate the frozen manifests without exposing confirmatory items to an evaluation runner.

    Checks per dataset: the registered pool sizes, duplicate indices and item IDs, indices inside the
    split, a content fingerprint on every item, index and fingerprint disjointness between pools, and
    the recorded seed, seed rule, split, revision and file checksums. Across datasets it runs
    :func:`find_overlaps` (index, content and BoolQ passage overlap, the attention pool included).

    ``expected[key]`` may carry ``revision``, ``split``, ``n_total`` and ``file_sha256`` from the fetch
    manifest; each is compared when present. Nothing here calls :func:`indices`.
    """
    report: dict[str, Any] = {"seed": SEED, "pool_sizes_registered": dict(POOL_SIZES), "datasets": {}}
    problems: list[str] = []
    manifests, ignored = iter_manifests(samples_dir)
    report["files_ignored"] = ignored
    report["manifest_files"] = sorted(p.name for p, _ in manifests)
    for key in keys:
        rec: dict[str, Any] = {}
        try:
            saved = manifest(key, samples_dir)
        except PoolError as error:
            problems.append(f"{key}: {error}")
            report["datasets"][key] = {"error": str(error)}
            continue
        rec["split"] = saved.get("split")
        rec["revision"] = saved.get("revision")
        rec["n_total"] = saved.get("n_total")
        rec["rows_sha256"] = saved.get("rows_sha256")
        rec["file_sha256"] = saved.get("file_sha256")
        rec["created_at"] = saved.get("created_at")
        if saved.get("seed") != SEED:
            problems.append(f"{key}: seed {saved.get('seed')} != registered {SEED}")
        if saved.get("seed_rule") != "SEED + crc32(dataset key)":
            problems.append(f"{key}: seed rule {saved.get('seed_rule')!r} is not the registered rule")
        if saved.get("pool_sizes") != POOL_SIZES:
            problems.append(f"{key}: recorded pool sizes {saved.get('pool_sizes')} != registered {POOL_SIZES}")
        want = (expected or {}).get(key, {})
        for field_name in ("revision", "split", "n_total"):
            if field_name in want and saved.get(field_name) != want[field_name]:
                problems.append(f"{key}: {field_name} {saved.get(field_name)!r} != fetched {want[field_name]!r}")
        if "file_sha256" in want and sorted(saved.get("file_sha256") or []) != sorted(want["file_sha256"] or []):
            problems.append(f"{key}: file checksums differ from the fetch manifest")
        counts, digests, index_sets, fp_sets = {}, {}, {}, {}
        n_total = saved.get("n_total")
        for pool, expected_size in POOL_SIZES.items():
            items = saved["pools"].get(pool)
            if items is None:
                problems.append(f"{key}/{pool}: missing from the frozen allocation")
                continue
            counts[pool] = len(items)
            digests[pool] = pool_digest(key, pool, samples_dir)
            if len(items) != expected_size:
                problems.append(f"{key}/{pool}: {len(items)} items, expected {expected_size}")
            idx = [e["index"] for e in items]
            index_sets[pool] = set(idx)
            if len(index_sets[pool]) != len(idx):
                problems.append(f"{key}/{pool}: duplicate indices")
            ids = [e["item_id"] for e in items]
            if len(set(ids)) != len(ids):
                problems.append(f"{key}/{pool}: duplicate item IDs")
            if isinstance(n_total, int) and (min(idx, default=0) < 0 or max(idx, default=0) >= n_total):
                problems.append(f"{key}/{pool}: indices outside the split (n_total={n_total})")
            missing_fp = sum(1 for e in items if not e.get("fingerprint"))
            if missing_fp:
                problems.append(f"{key}/{pool}: {missing_fp} items without a content fingerprint")
            fp_sets[pool] = {e["fingerprint"] for e in items if e.get("fingerprint")}
        names = list(index_sets)
        overlaps = []
        for i, a in enumerate(names):
            for b in names[i + 1:]:
                shared_idx = index_sets[a] & index_sets[b]
                if shared_idx:
                    overlaps.append(f"{a}&{b}: {len(shared_idx)} shared indices")
                shared_fp = fp_sets.get(a, set()) & fp_sets.get(b, set())
                if shared_fp:
                    overlaps.append(f"{a}&{b}: {len(shared_fp)} shared content fingerprints")
        problems += [f"{key}: {o}" for o in overlaps]
        rec.update({"pool_counts": counts, "pool_digests": digests, "within_key_overlap": overlaps,
                    "confirmatory_reserved": counts.get("confirmatory") == POOL_SIZES["confirmatory"]})
        report["datasets"][key] = rec
    attention = samples_dir / "attention_backend.json"
    if attention.exists():
        saved = json.loads(attention.read_text(encoding="utf-8"))
        items = saved.get("items", [])
        report["attention_backend"] = {
            "n_items": len(items),
            "sources": sorted({f"{e['dataset']}/{e['split']}" for e in items}),
            "revisions": saved.get("revisions"), "seeds": saved.get("seeds"),
            "n_boolq_train_excluded_shared_passages": saved.get("n_boolq_train_excluded"),
        }
        eval_splits = {(report["datasets"].get(k, {}) or {}).get("split") for k in keys}
        shared_split = sorted({f"{e['dataset']}/{e['split']}" for e in items
                               if e["split"] in eval_splits and e["dataset"] in set(keys)})
        if shared_split:
            problems.append(f"attention pool draws from an evaluation split: {shared_split}")
        try:
            eval_passages = eval_pool_passages(samples_dir)
        except PoolError:
            eval_passages = set()
        shared_passages = {e["passage"] for e in items if e.get("passage")} & eval_passages
        report["attention_backend"]["shared_boolq_passages"] = len(shared_passages)
        if shared_passages:
            problems.append(f"attention pool shares {len(shared_passages)} BoolQ passages with an evaluation pool")
    else:
        report["attention_backend"] = None
    entries = all_entries(samples_dir)
    cross = find_overlaps(entries)
    report["n_entries"] = len(entries)
    report["cross_pool_overlaps"] = cross
    problems += [f"cross-pool overlap: {c}" for c in cross]
    report["problems"] = problems
    report["all_ok"] = not problems
    return report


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
    """Flatten every frozen pool manifest into (pool, dataset, split, index, fingerprint, passage) entries.

    Files in the samples directory that are not manifests are ignored (see :func:`iter_manifests`), so a
    report written alongside the manifests cannot break an evaluation run.
    """
    out = []
    for _path, saved in iter_manifests(samples_dir)[0]:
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
