"""Phase 3 pilot evaluation runner.

Pilots use only the **validation pool** of each dataset. The confirmatory pool is
fixed at the same time, from a seeded permutation of the evaluation split, and is never
evaluated or inspected by this module. Both index lists are frozen in
``results/evals/samples/<dataset>.json`` the first time a dataset is used. A later
call verifies them against that file instead of resampling.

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
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import random
import time
import zlib
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from llmlab.paths import RESULTS_DIR

SAMPLES_DIR = RESULTS_DIR / "evals" / "samples"
PILOT_DIR = RESULTS_DIR / "evals" / "pilot"
SAMPLE_SEED = 2026121950
VALIDATION_N = 50      # pilot / development pool per dataset
CONFIRMATORY_N = 300   # reserved for a later pre-registered comparison; never used here

# Token budgets: (non-thinking, thinking). Documented in docs/evaluation_protocol.md.
BUDGETS = {
    "numeric": (512, 2048),
    "multiple_choice": (32, 1024),
    "yes_no": (16, 1024),
    "instruction_following": (1024, 2048),
}


# ------------------------------------------------------------------ samples (pure + frozen)
def partition(key: str, n_total: int, seed: int = SAMPLE_SEED) -> dict[str, list[int]]:
    perm = list(range(n_total))
    random.Random(seed + zlib.crc32(key.encode())).shuffle(perm)
    val = perm[:VALIDATION_N]
    conf = perm[VALIDATION_N:VALIDATION_N + CONFIRMATORY_N]
    return {"validation": val, "confirmatory": sorted(conf)}


def rows_digest(rows: list[dict[str, Any]]) -> str:
    h = hashlib.sha256()
    for r in rows:
        h.update(json.dumps(r, sort_keys=True, default=str).encode())
    return h.hexdigest()


def frozen_samples(key: str, rows: list[dict[str, Any]], split: str, revision: str) -> dict[str, Any]:
    path = SAMPLES_DIR / f"{key}.json"
    digest = rows_digest(rows)
    if path.exists():
        saved = json.loads(path.read_text(encoding="utf-8"))
        if (saved["revision"], saved["split"], saved["n_total"], saved["rows_sha256"]) != (
                revision, split, len(rows), digest):
            raise ValueError(f"{key}: data differ from the frozen sample file {path}")
        return saved
    parts = partition(key, len(rows))
    saved = {"dataset": key, "revision": revision, "split": split, "n_total": len(rows), "rows_sha256": digest,
             "seed": SAMPLE_SEED, "validation_n": VALIDATION_N, "confirmatory_n": CONFIRMATORY_N,
             "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
             "rule": "validation = first validation_n of a seeded permutation (pilots only); confirmatory = next "
                     "confirmatory_n (reserved, not evaluated until a protocol is registered)", **parts}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(saved, indent=1), encoding="utf-8")
    return saved


def split_thinking(ids: list[int], end_think_id: int | None) -> tuple[list[int], list[int], bool | None]:
    """(thinking ids, answer ids, closed). ``closed`` is None when no thinking block was expected."""
    if end_think_id is None:
        return [], ids, None
    if end_think_id in ids:
        cut = len(ids) - ids[::-1].index(end_think_id)
        return ids[:cut], ids[cut:], True
    return ids, [], False


# ------------------------------------------------------------------ run
def _load_items(key: str, n: int) -> tuple[list[Any], dict[str, Any]]:
    from llmlab.evals.data import load_split
    from llmlab.evals.registry import ADAPTERS, load_dataset_registry

    entry = load_dataset_registry()[key]
    rows = load_split(key, entry["eval_split"])
    samples = frozen_samples(key, rows, entry["eval_split"], entry["revision"])
    idx = samples["validation"][:n]
    return [ADAPTERS[key](rows[i], i) for i in idx], samples


def run(model_key: str, datasets: list[str], n: int, thinking: bool | None, out_dir: Path | None = None,
        quantization: str = "none", attn: str = "sdpa", sdpa_backend: str | None = None) -> Path:
    import torch

    from llmlab.evals.records import make_record
    from llmlab.loader import LoadConfig, format_chat, load_model, unload
    from llmlab.registry import get_model
    from llmlab.telemetry import TelemetrySampler

    spec = get_model(model_key)
    if thinking is not None:
        if "enable_thinking" not in spec.chat_template_kwargs:
            raise ValueError(f"{model_key} has no thinking switch in the registry")
        spec = dataclasses.replace(spec, chat_template_kwargs={**spec.chat_template_kwargs,
                                                               "enable_thinking": thinking})
    mode = "default" if thinking is None else ("thinking" if thinking else "non_thinking")
    cfg = LoadConfig(precision="fp16", quantization=quantization, attn_implementation=attn, sdpa_backend=sdpa_backend)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out = out_dir or PILOT_DIR / f"{stamp}_{model_key}_{mode}_{cfg.label}"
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
            "chat_template_kwargs": spec.chat_template_kwargs, "budgets": BUDGETS, "n_requested": n,
            "decoding": "sampled (generation_config)" if thinking else "greedy",
            "sampling": {k: gen_cfg.get(k) for k in ("temperature", "top_p", "top_k")} if thinking else None,
            "started_at": stamp, "load_metadata": loaded.metadata}
    (out / "run.json").write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")
    try:
        with TelemetrySampler(interval_s=0.1) as sampler:
            for key in datasets:
                items, samples = _load_items(key, n)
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
                        "status": status, "error": error, "sample_pool": "validation",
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
def summarize_run(out: Path) -> dict[str, Any]:
    import numpy as np

    from llmlab.evals.records import summarize

    meta = json.loads((out / "run.json").read_text(encoding="utf-8"))
    result: dict[str, Any] = {"run": meta, "datasets": {}}
    for path in sorted(out.glob("*.jsonl")):
        recs = [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]
        n = len(recs)

        def mean(k: str) -> float | None:
            v = [r[k] for r in recs if r.get(k) is not None]
            return float(np.mean(v)) if v else None

        gen_tokens = sum(r["generated_tokens"] for r in recs)
        energy = [r["energy_j"] for r in recs if r.get("energy_j") is not None]
        result["datasets"][path.stem] = {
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
            "spill_items": sum((r.get("win_proc_shared_max_mib") or 0) > 64 for r in recs),
        }
    (out / "summary.json").write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")
    return result


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Phase 3 pilot evaluation (validation pool only)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--model", required=True)
    r.add_argument("--datasets", default="gsm8k,arc_easy,boolq,ifeval")
    r.add_argument("--n", type=int, default=20)
    r.add_argument("--thinking", choices=("on", "off"))
    r.add_argument("--quantization", default="none")
    r.add_argument("--sdpa-backend", choices=("cudnn",), default=None)
    s = sub.add_parser("summarize")
    s.add_argument("run_dir", type=Path)
    args = ap.parse_args(argv)
    if args.cmd == "run":
        if args.n > VALIDATION_N:
            ap.error(f"--n must be <= {VALIDATION_N} (the validation pool)")
        thinking = None if args.thinking is None else args.thinking == "on"
        out = run(args.model, args.datasets.split(","), args.n, thinking, quantization=args.quantization,
                  sdpa_backend=args.sdpa_backend)
        print(json.dumps(summarize_run(out)["datasets"], indent=2, default=str)[:6000])
        return 0
    print(json.dumps(summarize_run(args.run_dir), indent=2, default=str)[:8000])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
