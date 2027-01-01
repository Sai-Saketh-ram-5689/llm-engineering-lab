"""Phase 3 pilot evaluation runner.

Runs use the **pilot** pool (or the **dev** pool for debugging) of
``llmlab.evals.pools``. The reserved confirmatory pool cannot be selected. Pools are
frozen in ``results/evals/samples/<dataset>.json`` on first use and verified, together
with all other pools, for overlaps before every run.

Per item it records:
* the raw output, verbatim;
* strict and normalized scores, or IFEval strict/loose results;
* prompt, generated and thinking token counts;
* wall-clock latency (CUDA-synchronized);
* peak allocated VRAM;
* energy (NVML energy counter when supported, otherwise integrated power);
* whether generation hit the token budget, and whether the output was empty.

Qwen3 thinking mode: the chat template switch ``enable_thinking`` is set per run.
The thinking block is split off at the ``</think>`` token id and only the text after it
is scored. An unclosed thinking block (budget exhausted) is scored on an empty answer,
so it counts as a format failure, and it is flagged as ``thinking_truncated``.

Decoding: greedy for non-thinking runs. Thinking runs use the model's own
``generation_config`` sampling parameters (the vendor recommends against greedy decoding
in thinking mode), with a fixed per-item seed.

Usage::

    uv run python -m llmlab.evals.pilot run --model qwen2.5-0.5b-instruct --datasets gsm8k,arc_easy,boolq,ifeval --n 20
    uv run python -m llmlab.evals.pilot run --model qwen3-0.6b --thinking on --n 20
    uv run python -m llmlab.evals.pilot summarize results/evals/pilot/<run>
    uv run python -m llmlab.evals.pilot rescore results/evals/pilot/<run> [<run> ...]
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from llmlab.paths import RESULTS_DIR

PILOT_DIR = RESULTS_DIR / "evals" / "pilot"
RESCORED_DIR = RESULTS_DIR / "evals" / "pilot_rescored"  # derived; the recorded runs are never modified
SAMPLE_SEED = 2026121950  # per-item sampling seed base for thinking-mode decoding

# Shared GPU memory above this counts as spill. The seven 2026-12-31 pilots read a constant 78 MiB whatever
# the model size, which is fixed overhead rather than spill; the earlier limit of 64 flagged every item.
SPILL_SHARED_MIB = 128.0

# Token budgets: (non-thinking, thinking). Documented in docs/evaluation_protocol.md.
BUDGETS = {
    "numeric": (512, 2048),
    "multiple_choice": (32, 1024),
    "yes_no": (16, 1024),
    "instruction_following": (1024, 2048),
}


# ------------------------------------------------------------------ helpers
def split_thinking(ids: list[int], end_think_id: int | None) -> tuple[list[int], list[int], bool | None]:
    """(thinking ids, answer ids, closed). ``closed`` is None when no thinking block was expected."""
    if end_think_id is None:
        return [], ids, None
    if end_think_id in ids:
        cut = len(ids) - ids[::-1].index(end_think_id)
        return ids[:cut], ids[cut:], True
    return ids, [], False


# ------------------------------------------------------------------ run
def _load_items(key: str, n: int, pool: str) -> list[Any]:
    from llmlab.evals import pools
    from llmlab.evals.data import file_sha256s, load_split
    from llmlab.evals.registry import ADAPTERS, load_dataset_registry

    entry = load_dataset_registry()[key]
    rows = load_split(key, entry["eval_split"])
    pools.freeze(key, rows, entry["eval_split"], entry["revision"], file_sha256s(key, entry["eval_split"]))
    pools.verify_all()
    idx = pools.indices(key, pool)
    if n > len(idx):
        raise ValueError(f"{key}: requested {n} items but the {pool} pool has {len(idx)}")
    return [ADAPTERS[key](rows[i], i) for i in idx[:n]]


def run(model_key: str, datasets: list[str], n: int, thinking: bool | None, out_dir: Path | None = None,
        quantization: str = "none", attn: str = "sdpa", sdpa_backend: str | None = None,
        pool: str = "pilot", items_for: Callable[[str], list[Any]] | None = None) -> Path:
    """Evaluate one model. ``items_for`` lets a registered protocol supply its own items; without it only
    the dev and pilot pools can be evaluated."""
    import torch

    from llmlab.evals.records import make_record
    from llmlab.loader import LoadConfig, format_chat, load_model, unload
    from llmlab.registry import get_model
    from llmlab.telemetry import TelemetrySampler
    from llmlab.provenance import code_state

    spec = get_model(model_key)
    if thinking is not None:
        if "enable_thinking" not in spec.chat_template_kwargs:
            raise ValueError(f"{model_key} has no thinking switch in the registry")
        spec = dataclasses.replace(spec, chat_template_kwargs={**spec.chat_template_kwargs,
                                                               "enable_thinking": thinking})
    mode = "default" if thinking is None else ("thinking" if thinking else "non_thinking")
    cfg = LoadConfig(precision="fp16", quantization=quantization, attn_implementation=attn, sdpa_backend=sdpa_backend)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    if items_for is None and pool not in ("dev", "pilot"):
        raise ValueError("pool must be dev or pilot")
    out = out_dir or PILOT_DIR / f"{stamp}_{pool}_{model_key}_{mode}_{cfg.label}"
    out.mkdir(parents=True, exist_ok=True)
    loaded = load_model(spec, cfg)
    tok, model = loaded.tokenizer, loaded.model
    end_think = tok.convert_tokens_to_ids("</think>") if thinking else None
    if thinking and (end_think is None or end_think == tok.unk_token_id):
        raise ValueError("tokenizer has no </think> token")
    gen_cfg = spec.generation_config or {}
    eos_cfg = model.generation_config.eos_token_id
    eos_ids = set(eos_cfg if isinstance(eos_cfg, list) else [eos_cfg]) | {tok.eos_token_id}
    meta = {"model": model_key, "revision": spec.revision, "mode": mode, "load_config": cfg.label,
            "chat_template_kwargs": spec.chat_template_kwargs, "budgets": BUDGETS, "n_requested": n, "pool": pool,
            "decoding": "sampled (generation_config)" if thinking else "greedy",
            "sampling": {k: gen_cfg.get(k) for k in ("temperature", "top_p", "top_k")} if thinking else None,
            "started_at": stamp, "load_metadata": loaded.metadata,
            "code_state": code_state(out / "uncommitted.diff")}
    (out / "run.json").write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")
    try:
        with TelemetrySampler(interval_s=0.1) as sampler:
            for key in datasets:
                items = items_for(key) if items_for else _load_items(key, n, pool)
                path = out / f"{key}.jsonl"
                done = {json.loads(x)["item_id"] for x in path.read_text(encoding="utf-8").splitlines()} \
                    if path.exists() else set()
                for pos, item in enumerate(items):
                    if item.item_id in done:
                        continue
                    budget = BUDGETS[item.task_type][1 if thinking else 0]
                    prompt = format_chat(loaded, item.messages)
                    enc = tok(prompt, return_tensors="pt", add_special_tokens=False).to(loaded.input_device)
                    kwargs: dict[str, Any] = {"max_new_tokens": budget,
                                              "pad_token_id": tok.pad_token_id or tok.eos_token_id}
                    if thinking:
                        torch.manual_seed(SAMPLE_SEED + pos)
                        kwargs.update(do_sample=True, temperature=gen_cfg.get("temperature", 0.6),
                                      top_p=gen_cfg.get("top_p", 0.95), top_k=gen_cfg.get("top_k", 20))
                    else:
                        kwargs.update(do_sample=False, temperature=None, top_p=None, top_k=None)
                    torch.cuda.synchronize()
                    torch.cuda.reset_peak_memory_stats()
                    e0, t0 = sampler.energy_mj(), time.perf_counter()
                    status, error = "ok", None
                    try:
                        with torch.inference_mode(), cfg.sdpa_context():
                            gen = model.generate(**enc, **kwargs)
                        torch.cuda.synchronize()
                        new = gen[0, enc["input_ids"].shape[1]:].tolist()
                    except Exception as exc:  # noqa: BLE001 - recorded
                        status, error, new = "error", str(exc)[:400], []
                    t1, e1 = time.perf_counter(), sampler.energy_mj()
                    window = sampler.window_stats(t0, t1, e0, e1)
                    ended = bool(new) and new[-1] in eos_ids
                    think_ids, answer_ids, closed = split_thinking(new, end_think)
                    answer = tok.decode(answer_ids, skip_special_tokens=True).strip()
                    rec = make_record(item, answer, model_key, spec.revision,
                                      {"mode": mode, "max_new_tokens": budget, **{k: v for k, v in kwargs.items()
                                                                                  if k != "pad_token_id"}})
                    rec.update({
                        "status": status, "error": error, "sample_pool": pool,
                        "raw_output_full": tok.decode(new, skip_special_tokens=False),
                        "prompt_tokens": int(enc["input_ids"].shape[1]), "generated_tokens": len(new),
                        "thinking_tokens": len(think_ids), "answer_tokens": len(answer_ids),
                        "thinking_closed": closed, "thinking_truncated": closed is False,
                        "hit_budget": len(new) >= budget and not ended, "empty_answer": not answer,
                        "latency_s": t1 - t0, "peak_vram_mib": torch.cuda.max_memory_allocated() / 2**20,
                        "energy_j": window.get("energy_j"), "energy_method": window.get("energy_method"),
                        "gpu_temp_max_c": window.get("gpu_temp_max_c"),
                        "win_proc_shared_max_mib": window.get("win_proc_shared_max_mib"),
                    })
                    with path.open("a", encoding="utf-8") as fh:
                        fh.write(json.dumps(rec, default=str) + "\n")
                    print(f"{key} {item.item_id}: {rec.get('scores', {}).get('strict', {}).get('outcome', '')} "
                          f"{len(new)} tok {t1 - t0:.1f}s")
    finally:
        unload(loaded)
    return out


# ------------------------------------------------------------------ summary
def _read_records(path: Path) -> list[dict[str, Any]]:
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def summarize_run(out: Path) -> dict[str, Any]:
    meta = json.loads((out / "run.json").read_text(encoding="utf-8"))
    result = {"run": meta, "datasets": {p.stem: _dataset_summary(_read_records(p)) for p in sorted(out.glob("*.jsonl"))}}
    (out / "summary.json").write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")
    return result


def rescore_record(rec: dict[str, Any], task_type: str) -> dict[str, Any]:
    """The record with its normalized score recomputed for ``\\boxed{...}`` answers.

    The boxed rule sits directly after the strict one, so a record changes only when strict found nothing
    and a box holds an answer. Every other normalized score is the recorded one. Strict never changes.
    """
    from llmlab.evals.extract import extract_boxed, outcome

    if "scores" not in rec or rec["scores"]["strict"]["status"] != "no_answer":
        return rec
    boxed = extract_boxed(task_type, rec["raw_output"], "ABCDE")
    if boxed is None:
        return rec
    normalized = {**boxed.as_dict(), "outcome": outcome(boxed, rec["gold"], task_type == "numeric")}
    return {**rec, "scores": {**rec["scores"], "normalized": normalized}}


def rescore_run(run_dir: Path, out_root: Path | None = None) -> dict[str, Any]:
    """Write a corrected summary under ``pilot_rescored/<run>``. The recorded run is only read."""
    from llmlab.evals.registry import load_dataset_registry

    registry = load_dataset_registry()
    out = (out_root or RESCORED_DIR) / run_dir.name
    out.mkdir(parents=True, exist_ok=True)
    result: dict[str, Any] = {
        "run": json.loads((run_dir / "run.json").read_text(encoding="utf-8")),
        "rescoring": {"post_hoc": True, "rule": "boxed answers accepted in normalized mode; strict unchanged",
                      "spill_shared_mib": SPILL_SHARED_MIB, "source": run_dir.name, "source_sha256": {}},
        "datasets": {}}
    changes = []
    for path in sorted(run_dir.glob("*.jsonl")):
        result["rescoring"]["source_sha256"][path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
        old = _read_records(path)
        new = [rescore_record(r, registry[path.stem]["task_type"]) for r in old]
        result["datasets"][path.stem] = _dataset_summary(new)
        for a, b in zip(old, new):
            if "scores" in a and a["scores"]["normalized"]["outcome"] != b["scores"]["normalized"]["outcome"]:
                changes.append({"dataset": path.stem, "item_id": a["item_id"], "gold": a["gold"],
                                "recorded": a["scores"]["normalized"], "rescored": b["scores"]["normalized"]})
    result["rescoring"]["n_outcomes_changed"] = len(changes)
    (out / "changes.json").write_text(json.dumps(changes, indent=2), encoding="utf-8")
    (out / "summary.json").write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")
    return result


def _dataset_summary(recs: list[dict[str, Any]]) -> dict[str, Any]:
    import numpy as np

    from llmlab.evals.records import summarize

    n = len(recs)

    def mean(k: str) -> float | None:
        v = [r[k] for r in recs if r.get(k) is not None]
        return float(np.mean(v)) if v else None

    gen_tokens = sum(r["generated_tokens"] for r in recs)
    energy = [r["energy_j"] for r in recs if r.get("energy_j") is not None]
    return {
        **summarize(recs),
        "n_error": sum(r["status"] != "ok" for r in recs),
        "invalid_response_rate": sum(r["empty_answer"] or r["hit_budget"] or r["status"] != "ok"
                                     for r in recs) / n if n else None,
        "empty_answer_rate": sum(r["empty_answer"] for r in recs) / n if n else None,
        "hit_budget_rate": sum(r["hit_budget"] for r in recs) / n if n else None,
        "thinking_truncated_rate": sum(bool(r["thinking_truncated"]) for r in recs) / n if n else None,
        "prompt_tokens_mean": mean("prompt_tokens"), "generated_tokens_mean": mean("generated_tokens"),
        "thinking_tokens_mean": mean("thinking_tokens"),
        "latency_s_mean": mean("latency_s"),
        "latency_s_median": float(np.median([r["latency_s"] for r in recs])) if recs else None,
        "peak_vram_mib_max": max((r["peak_vram_mib"] for r in recs), default=None),
        "energy_j_mean": float(np.mean(energy)) if energy else None,
        "energy_j_per_generated_token": (sum(energy) / gen_tokens) if energy and gen_tokens
        and len(energy) == n else None,
        "energy_method": sorted({r.get("energy_method") for r in recs if r.get("energy_method")}),
        "spill_items": sum((r.get("win_proc_shared_max_mib") or 0) > SPILL_SHARED_MIB for r in recs),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Phase 3 pilot evaluation (pilot or dev pool only)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--model", required=True)
    r.add_argument("--datasets", default="gsm8k,arc_easy,boolq,ifeval")
    r.add_argument("--n", type=int, default=20)
    r.add_argument("--pool", choices=("pilot", "dev"), default="pilot")
    r.add_argument("--thinking", choices=("on", "off"))
    r.add_argument("--quantization", default="none")
    r.add_argument("--sdpa-backend", choices=("cudnn",), default=None)
    s = sub.add_parser("summarize")
    s.add_argument("run_dir", type=Path)
    c = sub.add_parser("rescore")
    c.add_argument("run_dirs", type=Path, nargs="+")
    args = ap.parse_args(argv)
    if args.cmd == "run":
        thinking = None if args.thinking is None else args.thinking == "on"
        out = run(args.model, args.datasets.split(","), args.n, thinking, quantization=args.quantization,
                  sdpa_backend=args.sdpa_backend, pool=args.pool)
        print(json.dumps(summarize_run(out)["datasets"], indent=2, default=str)[:6000])
        return 0
    if args.cmd == "rescore":
        for run_dir in args.run_dirs:
            r = rescore_run(run_dir)
            print(f"{run_dir.name}: {r['rescoring']['n_outcomes_changed']} normalized outcomes changed")
        return 0
    print(json.dumps(summarize_run(args.run_dir), indent=2, default=str)[:8000])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
