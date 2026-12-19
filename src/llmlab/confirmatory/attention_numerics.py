"""Phase 2D-F numerical agreement and downstream accuracy (protocol section 6).

Pre-registered in ``docs/protocols/phase2d_attention_backends.md``.

Stages (each writes its output when complete; finished stages are skipped on rerun):

1. ``ref32``: FP32 eager model. Final normed hidden states for the teacher-forced
   documents with L <= 2048 (secondary reference).
2. ``eager``: FP16 eager (arm A1). Reference hidden states for all documents, greedy
   generations and downstream predictions.
3. ``sdpa``: FP16 SDPA arms. Teacher-forced metrics for A2, A3, A4 and E1; greedy
   generations and downstream predictions for A2 and A4.

Logits are computed in FP32 as ``h @ W.T`` from each arm's final normed hidden
states, with the model's own LM-head weight (identical across loads up to the
bf16-to-fp16 conversion of the checkpoint).

Commands::

    uv run python -m llmlab.confirmatory.attention_numerics collect RUN_DIR
    uv run python -m llmlab.confirmatory.attention_numerics analyse RUN_DIR
"""

from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path
from typing import Any

import numpy as np

from llmlab.confirmatory.attention_backends import (
    BOOT_SEED,
    CI_EQUIVALENCE,
    CI_TWO_SIDED,
    MODEL_KEY,
    N_BOOT,
    arm_context,
)

TF_LENGTHS = (512, 2048, 4096)
TF_DOCS_PER_L = 8
GREEDY_DOCS_PER_L = 16
GREEDY_NEW_TOKENS = 128
REF32_MAX_L = 2048
BOOLQ_LONG_N = 300
BOOLQ_LONG_TOKENS = 3072
BOOLQ_LONG_TOL = 16
SEED_DOCS = 2026121942
SEED_BOOLQ_LONG = 2026121943
EQUIV_MARGIN_PP = 3.0
TF_ARMS_SDPA = ("sdpa_default", "sdpa_math", "sdpa_cudnn", "sdpa_math_reduced")
GEN_ARMS_SDPA = ("sdpa_default", "sdpa_cudnn")
CHUNK = 128
TOPK = 5


# ------------------------------------------------------------------ pure helpers
def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact McNemar p-value from discordant counts."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2**n
    return min(1.0, 2 * tail)


def paired_diff_ci(a: list[int], b: list[int], level: float, n_boot: int = N_BOOT,
                   seed: int = BOOT_SEED) -> tuple[float, float, float]:
    """Accuracy difference (a - b) in percentage points with a paired percentile bootstrap."""
    x = np.asarray(a, float) - np.asarray(b, float)
    point = float(x.mean() * 100)
    if not x.any():
        return point, 0.0, 0.0
    rng = np.random.default_rng(seed)
    means = x[rng.integers(0, len(x), (n_boot, len(x)))].mean(axis=1) * 100
    tail = (1 - level) / 2
    return point, float(np.quantile(means, tail)), float(np.quantile(means, 1 - tail))


def decide_hd5(equiv_ci: tuple[float, float], two_sided_ci: tuple[float, float],
               margin: float = EQUIV_MARGIN_PP) -> str:
    equivalent = -margin <= equiv_ci[0] and equiv_ci[1] <= margin
    different = two_sided_ci[0] > 0 or two_sided_ci[1] < 0
    if equivalent and different:
        return "equivalent within margin (small non-zero difference)"
    if equivalent:
        return "equivalent"
    if different:
        return "different"
    return "not established"


def first_divergence(a: list[int], b: list[int]) -> int | None:
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i
    return None if len(a) == len(b) else min(len(a), len(b))


def summarize(values: list[float]) -> dict[str, float | None]:
    if not values:
        return {"n": 0, "mean": None, "median": None, "p99": None, "max": None}
    v = np.asarray(values, float)
    return {"n": int(v.size), "mean": float(v.mean()), "median": float(np.median(v)),
            "p99": float(np.quantile(v, 0.99)), "max": float(v.max())}


# ------------------------------------------------------------------ inputs (deterministic)
def build_inputs(tokenizer, boolq_train: list[dict], arc_val: list[dict], fmt,
                 excluded_passages: set[str] | None = None,
                 excluded_fingerprints: set[str] | None = None) -> dict[str, Any]:
    """Documents, ARC-Easy-val and BoolQ-long prompts. ``fmt(messages) -> str`` applies the chat template.

    BoolQ-train rows whose passage hash is in ``excluded_passages`` (passages of the BoolQ
    dev/pilot/confirmatory pools) are never used, and neither is any row whose content
    fingerprint occurs in an evaluation pool (protocol section 8, amendment A1).
    Returns the inputs plus ``pool_entries``: every dataset row used, for the frozen
    attention_backend pool.
    """
    from llmlab.evals.pools import fingerprint, passage_hash
    from llmlab.evals.registry import adapt_arc, adapt_boolq

    excluded_passages = excluded_passages or set()
    excluded_fingerprints = excluded_fingerprints or set()
    allowed = [i for i, r in enumerate(boolq_train) if passage_hash(r["passage"]) not in excluded_passages
               and fingerprint(r) not in excluded_fingerprints]
    order = allowed[:]
    random.Random(SEED_DOCS).shuffle(order)
    cursor = 0
    used_passages: set[str] = set()
    entries: list[dict[str, Any]] = []

    def entry(i: int, role: str) -> None:
        row = boolq_train[i]
        entries.append({"dataset": "boolq", "split": "train", "index": i, "fingerprint": fingerprint(row),
                        "passage": passage_hash(row["passage"]), "role": role})

    def document(L: int) -> list[int]:
        nonlocal cursor
        ids: list[int] = []
        while len(ids) < L:
            i = order[cursor]
            row = boolq_train[i]
            cursor += 1
            used_passages.add(row["passage"])
            entry(i, "document")
            ids += tokenizer.encode(row["passage"].strip() + "\n\n", add_special_tokens=False)
        return ids[:L]

    docs = {"tf": {L: [document(L) for _ in range(TF_DOCS_PER_L)] for L in TF_LENGTHS},
            "greedy": {L: [document(L) for _ in range(GREEDY_DOCS_PER_L)] for L in TF_LENGTHS}}

    arc = []
    n_arc_excluded = 0
    for i, row in enumerate(arc_val):
        if fingerprint(row) in excluded_fingerprints:
            n_arc_excluded += 1
            continue
        item = adapt_arc(row, i, "arc_easy")
        arc.append({"item_id": item.item_id, "prompt": fmt(item.messages), "gold": item.gold, "labels": item.labels})
        entries.append({"dataset": "arc_easy", "split": "validation", "index": i, "fingerprint": fingerprint(row),
                        "role": "arc_item"})

    eligible = [i for i in allowed if boolq_train[i]["passage"] not in used_passages]
    rng = random.Random(SEED_BOOLQ_LONG)
    targets = sorted(rng.sample(eligible, BOOLQ_LONG_N))
    pool = [i for i in eligible if i not in set(targets)]
    boolq_long = []
    for t in targets:
        entry(t, "boolq_long_target")
        item = adapt_boolq(boolq_train[t], t)
        distractor_ids: list[int] = []
        picks = rng.sample(pool, 40)
        for j in picks:
            if boolq_train[j]["passage"] == boolq_train[t]["passage"]:
                continue
            entry(j, "boolq_long_distractor")
            distractor_ids += tokenizer.encode(boolq_train[j]["passage"].strip() + "\n\n", add_special_tokens=False)
            if len(distractor_ids) > BOOLQ_LONG_TOKENS:
                break

        def render(k: int) -> str:
            pre = tokenizer.decode(distractor_ids[:k])
            content = "Unrelated documents:\n\n" + pre.strip() + "\n\n" + item.messages[0]["content"]
            return fmt([{"role": "user", "content": content}])

        lo, hi = 0, len(distractor_ids)
        best = None
        while lo <= hi:
            mid = (lo + hi) // 2
            n = len(tokenizer.encode(render(mid), add_special_tokens=False))
            if abs(n - BOOLQ_LONG_TOKENS) <= BOOLQ_LONG_TOL:
                best = mid
                break
            if n < BOOLQ_LONG_TOKENS:
                lo = mid + 1
            else:
                hi = mid - 1
        prompt = render(best if best is not None else max(lo - 1, 0))
        boolq_long.append({"item_id": item.item_id, "prompt": prompt, "gold": item.gold,
                           "n_tokens": len(tokenizer.encode(prompt, add_special_tokens=False)),
                           "within_tolerance": best is not None})
    return {"docs": docs, "arc_easy_val": arc, "boolq_long": boolq_long, "pool_entries": entries,
            "n_boolq_train_excluded": len(boolq_train) - len(allowed), "n_arc_val_excluded": n_arc_excluded}


# ------------------------------------------------------------------ GPU work
def _hidden(model, ids: list[int]):
    import torch

    x = torch.tensor([ids], device="cuda:0")
    with torch.inference_mode():
        h = model.model(input_ids=x, attention_mask=torch.ones_like(x)).last_hidden_state[0]
    return h


def _tf_metrics(h_ref, h_arm, weight) -> dict[str, list]:
    """Per-position metrics between two hidden-state sequences (both on GPU)."""
    import torch

    out: dict[str, list] = {"max_abs_dlogit": [], "kl": [], "tv": [], "top1_equal": [], "top5_equal": [],
                            "top5_overlap": []}
    with torch.inference_mode():
        for s in range(0, h_ref.shape[0], CHUNK):
            a = h_ref[s:s + CHUNK].float() @ weight.T
            b = h_arm[s:s + CHUNK].float() @ weight.T
            out["max_abs_dlogit"] += (a - b).abs().amax(dim=-1).tolist()
            la, lb = torch.log_softmax(a, -1), torch.log_softmax(b, -1)
            pa = la.exp()
            out["kl"] += (pa * (la - lb)).sum(-1).clamp_min(0).tolist()
            out["tv"] += (0.5 * (pa - lb.exp()).abs().sum(-1)).tolist()
            ta, tb = a.topk(TOPK, -1).indices, b.topk(TOPK, -1).indices
            out["top1_equal"] += (ta[:, 0] == tb[:, 0]).tolist()
            sa, sb = ta.sort(-1).values, tb.sort(-1).values
            out["top5_equal"] += (sa == sb).all(-1).tolist()
            overlap = (ta[:, :, None] == tb[:, None, :]).any(-1).sum(-1) / TOPK
            out["top5_overlap"] += overlap.tolist()
            del a, b, la, lb, pa
    return out


def _answer_ids(tokenizer, words: list[str]) -> list[int]:
    ids = []
    for w in words:
        enc = tokenizer.encode(w, add_special_tokens=False)
        if len(enc) != 1:
            raise ValueError(f"answer token {w!r} is not a single token: {enc}")
        ids.append(enc[0])
    return ids


def _predict(model, tokenizer, prompt: str, groups: dict[str, list[int]]) -> dict[str, Any]:
    import torch

    enc = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to("cuda:0")
    with torch.inference_mode():
        logits = model(**enc, logits_to_keep=1).logits[0, -1].float()
    scores = {label: float(logits[ids].max()) for label, ids in groups.items()}
    allowed = {i for ids in groups.values() for i in ids}
    return {"pred": max(scores, key=scores.get), "scores": scores,
            "unrestricted_argmax_is_answer": int(logits.argmax()) in allowed, "n_tokens": int(enc["input_ids"].shape[1])}


def _downstream(model, tokenizer, inputs, arm: str) -> list[dict[str, Any]]:
    yes = _answer_ids(tokenizer, ["yes", "Yes"])
    no = _answer_ids(tokenizer, ["no", "No"])
    rows = []
    with arm_context(arm):
        for item in inputs["arc_easy_val"]:
            groups = {lab: _answer_ids(tokenizer, [lab]) for lab in item["labels"]}
            p = _predict(model, tokenizer, item["prompt"], groups)
            rows.append({"task": "arc_easy_val", "arm": arm, "item_id": item["item_id"], "gold": item["gold"],
                         **p, "correct": p["pred"] == item["gold"]})
        for item in inputs["boolq_long"]:
            p = _predict(model, tokenizer, item["prompt"], {"yes": yes, "no": no})
            rows.append({"task": "boolq_long", "arm": arm, "item_id": item["item_id"], "gold": item["gold"],
                         **p, "correct": p["pred"] == item["gold"]})
    return rows


def _greedy(model, tokenizer, inputs, arm: str) -> list[dict[str, Any]]:
    import torch

    rows = []
    with arm_context(arm):
        for L, docs in inputs["docs"]["greedy"].items():
            for d, ids in enumerate(docs):
                x = torch.tensor([ids], device="cuda:0")
                with torch.inference_mode():
                    out = model.generate(input_ids=x, attention_mask=torch.ones_like(x), do_sample=False,
                                         max_new_tokens=GREEDY_NEW_TOKENS, min_new_tokens=GREEDY_NEW_TOKENS,
                                         pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id)
                rows.append({"arm": arm, "L": int(L), "doc": d, "tokens": out[0, len(ids):].tolist()})
    return rows


def collect(run_dir: Path) -> Path:
    import torch

    from llmlab.env import _power_plugged
    from llmlab.evals.data import load_split
    from llmlab.loader import LoadConfig, format_chat, load_model, unload
    from llmlab.memory import cuda_cleanup
    from llmlab.registry import get_model

    from llmlab.evals import pools
    from llmlab.evals.data import file_sha256s
    from llmlab.evals.registry import load_dataset_registry

    out = run_dir / "numerics"
    out.mkdir(parents=True, exist_ok=True)
    spec = get_model(MODEL_KEY)
    boolq_train = load_split("boolq", "train")
    arc_val = load_split("arc_easy", "validation")
    registry = load_dataset_registry()
    for key in ("boolq", "arc_easy"):  # evaluation pools first, so the attention pool can exclude them
        e = registry[key]
        pools.freeze(key, load_split(key, e["eval_split"]), e["eval_split"], e["revision"],
                     file_sha256s(key, e["eval_split"]))
    excluded = pools.eval_pool_passages()
    excluded_fp = {e["fingerprint"] for e in pools.all_entries() if e["pool"] != "attention_backend"}

    def stage_done(name: str) -> bool:
        return (out / f"stage_{name}.done").exists()

    from llmlab.provenance import code_state

    def mark(name: str, extra: dict[str, Any]) -> None:
        state = code_state(out / f"uncommitted_{name}.diff")
        (out / f"stage_{name}.done").write_text(json.dumps({"ac_power": _power_plugged(), "code_state": state,
                                                            **extra}), encoding="utf-8")

    def append(name: str, rows: list[dict[str, Any]]) -> None:
        with (out / name).open("a", encoding="utf-8") as fh:
            for r in rows:
                fh.write(json.dumps(r) + "\n")

    inputs = None
    # Stage 1: FP32 eager reference hidden states (L <= 2048).
    if not stage_done("ref32"):
        loaded = load_model(spec, LoadConfig(precision="fp32", attn_implementation="eager"))
        try:
            inputs = build_inputs(loaded.tokenizer, boolq_train, arc_val, lambda m: format_chat(loaded, m), excluded,
                                  excluded_fp)
            # Deduplicate entries (a passage may serve as distractor for several targets) and freeze the pool.
            uniq = {(e["dataset"], e["split"], e["index"]): e for e in inputs["pool_entries"]}
            pools.write_attention_pool(list(uniq.values()), {
                "seeds": {"documents": SEED_DOCS, "boolq_long": SEED_BOOLQ_LONG},
                "revisions": {k: registry[k]["revision"] for k in ("boolq", "arc_easy")},
                "file_sha256": {"boolq/train": file_sha256s("boolq", "train"),
                                "arc_easy/validation": file_sha256s("arc_easy", "validation")},
                "n_boolq_train_excluded_shared_passages": inputs["n_boolq_train_excluded"],
                "n_arc_val_excluded_duplicates": inputs["n_arc_val_excluded"],
                "protocol": "docs/protocols/phase2d_attention_backends.md"})
            pools.verify_all()
            (out / "inputs.json").write_text(json.dumps(inputs), encoding="utf-8")
            ref32 = {f"{L}/{d}": _hidden(loaded.model, ids).cpu()  # FP32 hidden states
                     for L, docs in inputs["docs"]["tf"].items() if int(L) <= REF32_MAX_L
                     for d, ids in enumerate(docs)}
            torch.save(ref32, out / "ref32_hidden.pt")
        finally:
            unload(loaded)
            cuda_cleanup()
        mark("ref32", {})
    inputs = json.loads((out / "inputs.json").read_text(encoding="utf-8"))

    # Stage 2: FP16 eager (A1) reference, greedy and downstream.
    if not stage_done("eager"):
        loaded = load_model(spec, LoadConfig(precision="fp16", attn_implementation="eager"))
        try:
            weight = loaded.model.lm_head.weight.float()
            ref32 = torch.load(out / "ref32_hidden.pt")
            ref16, tf_rows = {}, []
            for L, docs in inputs["docs"]["tf"].items():
                for d, ids in enumerate(docs):
                    h = _hidden(loaded.model, ids)
                    ref16[f"{L}/{d}"] = h.cpu()
                    if f"{L}/{d}" in ref32:
                        m = _tf_metrics(ref32[f"{L}/{d}"].to("cuda:0"), h, weight)
                        tf_rows.append({"arm": "eager", "reference": "eager_fp32", "L": int(L), "doc": d, **m})
            torch.save(ref16, out / "ref16_hidden.pt")
            del weight
            append("teacher_forced.jsonl", tf_rows)
            append("greedy.jsonl", _greedy(loaded.model, loaded.tokenizer, inputs, "eager"))
            append("downstream.jsonl", _downstream(loaded.model, loaded.tokenizer, inputs, "eager"))
        finally:
            unload(loaded)
            cuda_cleanup()
        mark("eager", {})

    # Stage 3: SDPA arms.
    if not stage_done("sdpa"):
        loaded = load_model(spec, LoadConfig(precision="fp16", attn_implementation="sdpa"))
        try:
            weight = loaded.model.lm_head.weight.float()
            ref16 = torch.load(out / "ref16_hidden.pt")
            ref32 = torch.load(out / "ref32_hidden.pt")
            for arm in TF_ARMS_SDPA:
                rows = []
                with arm_context(arm):
                    for L, docs in inputs["docs"]["tf"].items():
                        for d, ids in enumerate(docs):
                            h = _hidden(loaded.model, ids)
                            key = f"{L}/{d}"
                            rows.append({"arm": arm, "reference": "eager_fp16", "L": int(L), "doc": d,
                                         **_tf_metrics(ref16[key].to("cuda:0"), h, weight)})
                            if key in ref32:
                                rows.append({"arm": arm, "reference": "eager_fp32", "L": int(L), "doc": d,
                                             **_tf_metrics(ref32[key].to("cuda:0"), h, weight)})
                append("teacher_forced.jsonl", rows)
            del weight
            for arm in GEN_ARMS_SDPA:
                append("greedy.jsonl", _greedy(loaded.model, loaded.tokenizer, inputs, arm))
                append("downstream.jsonl", _downstream(loaded.model, loaded.tokenizer, inputs, arm))
        finally:
            unload(loaded)
            cuda_cleanup()
        mark("sdpa", {})
    return out


# ------------------------------------------------------------------ analysis
def _jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()] if path.exists() else []


def analyse(out: Path) -> dict[str, Any]:
    from llmlab.evals.records import wilson_ci

    tf = _jsonl(out / "teacher_forced.jsonl")
    teacher: dict[str, Any] = {}
    for r in tf:
        key = f"{r['arm']} vs {r['reference']} L={r['L']}"
        acc = teacher.setdefault(key, {k: [] for k in ("max_abs_dlogit", "kl", "tv", "top1_equal", "top5_equal",
                                                       "top5_overlap")})
        for k in acc:
            acc[k] += r[k]
    teacher_summary = {key: {"max_abs_dlogit": summarize(v["max_abs_dlogit"]), "kl": summarize(v["kl"]),
                             "tv": summarize(v["tv"]), "top1_agreement": float(np.mean(v["top1_equal"])),
                             "top5_set_agreement": float(np.mean(v["top5_equal"])),
                             "top5_overlap_mean": float(np.mean(v["top5_overlap"])), "n_positions": len(v["kl"])}
                       for key, v in sorted(teacher.items())}

    greedy = _jsonl(out / "greedy.jsonl")
    ref = {(g["L"], g["doc"]): g["tokens"] for g in greedy if g["arm"] == "eager"}
    greedy_summary: dict[str, Any] = {}
    for arm in GEN_ARMS_SDPA:
        for L in TF_LENGTHS:
            rows = [g for g in greedy if g["arm"] == arm and g["L"] == L and (L, g["doc"]) in ref]
            divs = [first_divergence(ref[(L, g["doc"])], g["tokens"]) for g in rows]
            greedy_summary[f"{arm} L={L}"] = {
                "n_prompts": len(rows), "identical": sum(d is None for d in divs),
                "first_divergence": sorted(d for d in divs if d is not None),
                "tokens_compared_per_prompt": GREEDY_NEW_TOKENS}

    down = _jsonl(out / "downstream.jsonl")
    tasks: dict[str, Any] = {}
    secondary: dict[str, Any] = {}
    for task in ("arc_easy_val", "boolq_long"):
        by_arm = {arm: {r["item_id"]: r for r in down if r["task"] == task and r["arm"] == arm}
                  for arm in ("eager",) + GEN_ARMS_SDPA}
        acc = {}
        for arm, rows in by_arm.items():
            n, k = len(rows), sum(r["correct"] for r in rows.values())
            acc[arm] = {"n": n, "correct": k, "accuracy": k / n if n else None, "wilson95": wilson_ci(k, n),
                        "format_valid_rate": (sum(r["unrestricted_argmax_is_answer"] for r in rows.values()) / n)
                        if n else None}
        for arm in GEN_ARMS_SDPA:
            common = sorted(set(by_arm[arm]) & set(by_arm["eager"]))
            if not common:
                continue
            a = [int(by_arm[arm][i]["correct"]) for i in common]
            e = [int(by_arm["eager"][i]["correct"]) for i in common]
            b = sum(x == 1 and y == 0 for x, y in zip(a, e))
            c = sum(x == 0 and y == 1 for x, y in zip(a, e))
            point, elo, ehi = paired_diff_ci(a, e, CI_EQUIVALENCE)
            _, tlo, thi = paired_diff_ci(a, e, CI_TWO_SIDED)
            same_pred = sum(by_arm[arm][i]["pred"] == by_arm["eager"][i]["pred"] for i in common) / len(common)
            entry = {"n_paired": len(common), "diff_pp": point, "equiv_ci_pp": [elo, ehi], "two_sided_ci_pp": [tlo, thi],
                     "discordant_arm_only_correct": b, "discordant_eager_only_correct": c,
                     "mcnemar_exact_p": mcnemar_exact(b, c), "prediction_agreement": same_pred,
                     "decision": decide_hd5((elo, ehi), (tlo, thi))}
            if arm == "sdpa_cudnn":
                tasks[task] = {**entry, "accuracy": acc}
            else:
                secondary[f"{task} {arm} vs eager"] = entry
    complete = all((out / f"stage_{s}.done").exists() for s in ("ref32", "eager", "sdpa"))
    return {"stages_complete": complete,
            "H-D5": {"tasks": tasks, "margin_pp": EQUIV_MARGIN_PP} if complete and tasks else
                    {"status": "numerics incomplete"},
            "secondary_downstream": secondary, "teacher_forced": teacher_summary, "greedy": greedy_summary}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Phase 2D-F numerical agreement")
    ap.add_argument("cmd", choices=("collect", "analyse"))
    ap.add_argument("run_dir", type=Path)
    args = ap.parse_args(argv)
    if args.cmd == "collect":
        collect(args.run_dir)
    res = analyse(args.run_dir / "numerics")
    (args.run_dir / "numerics" / "numerics_summary.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps({"H-D5": res["H-D5"], "greedy": res["greedy"]}, indent=2)[:4000])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
