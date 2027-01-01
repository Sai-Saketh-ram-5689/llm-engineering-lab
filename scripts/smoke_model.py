"""Inference smoke test for a downloaded model: load from the local cache, greedy-generate a few tokens, check finite logits.

Uses the benchmark lock (GPU). Writes results/model_smoke/<key>.json; exit 0 only if every check passes.
Usage: uv run python scripts/smoke_model.py KEY
"""
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
CONFIG = {"qwen3-0.6b": ("fp16", "none"), "smollm2-360m-instruct": ("fp16", "none"), "qwen3-1.7b": ("fp16", "nf4")}  # 1.7B fp16 does not fit 4 GiB


def main(key: str) -> int:
    import torch

    from llmlab.benchlock import BenchmarkLockError, benchmark_lock
    from llmlab.loader import LoadConfig, load_model, unload
    from llmlab.registry import get_model, local_snapshot

    spec = get_model(key)
    precision, quant = CONFIG.get(key, ("fp16", "none"))
    out = ROOT / "results" / "model_smoke"
    out.mkdir(parents=True, exist_ok=True)
    result = {"model": key, "repo_id": spec.repo_id, "revision": spec.revision, "precision": precision, "quantization": quant,
              "snapshot": str(local_snapshot(spec)), "checks": {}, "ok": False}
    try:
        with benchmark_lock("model_smoke"):
            t0 = time.time()
            loaded = load_model(spec, LoadConfig(precision=precision, quantization=quant, attn_implementation="sdpa"))
            result["load_s"] = round(time.time() - t0, 1)
            tok, model = loaded.tokenizer, loaded.model
            prompt = "The capital of France is"
            ids = tok(prompt, return_tensors="pt").to("cuda:0")
            with torch.no_grad():
                logits = model(**ids).logits
                gen = model.generate(**ids, max_new_tokens=12, do_sample=False)
            text = tok.decode(gen[0][ids["input_ids"].shape[1]:], skip_special_tokens=True)
            result["generated_text"] = text
            result["peak_alloc_mib"] = round(torch.cuda.max_memory_allocated() / 2**20, 1)
            result["checks"] = {"logits_finite": bool(torch.isfinite(logits).all().item()),
                                "generated_12_tokens": int(gen.shape[1] - ids["input_ids"].shape[1]) == 12,
                                "text_nonempty": bool(text.strip())}
            unload(loaded)
    except BenchmarkLockError as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 7
    except Exception as error:  # noqa: BLE001
        result["error"] = f"{type(error).__name__}: {error}"[:400]
    result["ok"] = bool(result["checks"]) and all(result["checks"].values())
    (out / f"{key}.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    print(json.dumps({k: result[k] for k in ("model", "ok", "checks", "generated_text") if k in result}))
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
