"""Phase 3 confirmatory comparison M1: Qwen2.5-1.5B vs Qwen3-1.7B, both NF4, non-thinking.

Protocol: ``docs/protocols/phase3_model_comparison.md``. The constants below are the registered design.

This is the only code that reads confirmatory items, and it does so only when the protocol and every
file that decides a score are committed and unmodified (:func:`check_registered`). Each model runs in its own
process into a fixed directory, so an interrupted run resumes item by item. :func:`analyse` refuses
to compute anything until both models are complete, which rules out interim looks.

Usage::

    uv run python -m llmlab.confirmatory.model_comparison check
    uv run python -m llmlab.confirmatory.model_comparison run --model qwen3-1.7b
    uv run python -m llmlab.confirmatory.model_comparison analyse
"""

from __future__ import annotations

import argparse
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from llmlab.evals import pools
from llmlab.paths import RESULTS_DIR
from llmlab.stats import holm_bonferroni, mcnemar_exact

ROOT = RESULTS_DIR.parent
OUT_DIR = RESULTS_DIR / "confirmatory" / "phase3_model_comparison"

# ------------------------------------------------------------------ registered design
MODEL_A, MODEL_B = "qwen2.5-1.5b-instruct", "qwen3-1.7b"  # differences are B - A
THINKING = {MODEL_A: None, MODEL_B: False}
QUANTIZATION = "nf4"
N_ITEMS = {"arc_easy": 300, "boolq": 300, "gsm8k": 200}  # first N of the frozen confirmatory order
PREDICTION = {"gsm8k": ("H-M1", +1), "boolq": ("H-M2", -1), "arc_easy": ("H-M3", 0)}
ALPHA = 0.05
MAX_ERROR_RATE = 0.02
BOOTSTRAP_SEED, N_BOOTSTRAP = 2027010101, 10_000

PROTOCOL = "docs/protocols/phase3_model_comparison.md"
REGISTERED_FILES = (
    PROTOCOL, "src/llmlab/confirmatory/model_comparison.py", "src/llmlab/evals/pilot.py",
    "src/llmlab/evals/extract.py", "src/llmlab/evals/records.py", "src/llmlab/evals/registry.py",
    "src/llmlab/evals/pools.py", "src/llmlab/stats.py", "src/llmlab/loader.py", "configs/models.yaml",
    "configs/datasets.yaml", *(f"results/evals/samples/{k}.json" for k in N_ITEMS),
)


class NotRegistered(RuntimeError):
    pass


def check_registered(root: Path = ROOT, files: tuple[str, ...] = REGISTERED_FILES) -> str:
    """The HEAD commit, or :class:`NotRegistered` when a registered file is untracked or modified."""
    def git(*args: str) -> subprocess.CompletedProcess:
        return subprocess.run(["git", *args], cwd=root, capture_output=True, text=True)

    for f in files:
        if git("ls-files", "--error-unmatch", "--", f).returncode != 0:
            raise NotRegistered(f"{f} is not committed; the confirmatory pool stays reserved")
    changed = git("diff", "--name-only", "HEAD", "--", *files)
    if changed.returncode != 0:
        raise NotRegistered(f"git diff failed: {changed.stderr.strip()[:200]}")
    if changed.stdout.strip():
        raise NotRegistered(f"modified since the last commit: {changed.stdout.split()}")
    return git("rev-parse", "HEAD").stdout.strip()


def registered_entries(key: str, samples_dir: Path = pools.SAMPLES_DIR) -> list[dict[str, Any]]:
    """Index and item ID of the registered items, in frozen order."""
    items = pools.manifest(key, samples_dir)["pools"]["confirmatory"][:N_ITEMS[key]]
    if len(items) != N_ITEMS[key]:
        raise pools.PoolError(f"{key}: {len(items)} confirmatory items, {N_ITEMS[key]} registered")
    return items


def record_ids(key: str) -> list[str]:
    """Registered item IDs as the dataset adapters write them in the records.

    The frozen manifest uses ``<key>:<source id or index>``; the adapters write the bare source id when the
    dataset has one (ARC) and ``<key>-<index>`` otherwise.
    """
    out = []
    for e in registered_entries(key):
        source = e["item_id"].removeprefix(f"{key}:")
        out.append(f"{key}-{source}" if source == str(e["index"]) else source)
    return out


def load_items(key: str) -> list[Any]:
    check_registered()
    from llmlab.evals.data import file_sha256s, load_split
    from llmlab.evals.registry import ADAPTERS, load_dataset_registry

    entry = load_dataset_registry()[key]
    rows = load_split(key, entry["eval_split"])
    pools.freeze(key, rows, entry["eval_split"], entry["revision"], file_sha256s(key, entry["eval_split"]))
    pools.verify_all()
    return [ADAPTERS[key](rows[e["index"]], e["index"]) for e in registered_entries(key)]


# ------------------------------------------------------------------ run
def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()] if path.exists() else []


def prepare_resume(run_dir: Path) -> None:
    """Keep the earlier run.json, and set aside a last line cut short by a killed process."""
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    meta = run_dir / "run.json"
    if meta.exists():
        meta.replace(run_dir / f"run_before_{stamp}.json")
    for path in run_dir.glob("*.jsonl"):
        lines = path.read_text(encoding="utf-8").splitlines()
        if lines:
            try:
                json.loads(lines[-1])
            except ValueError:
                (run_dir / f"{path.stem}.torn_{stamp}.txt").write_text(lines[-1], encoding="utf-8")
                path.write_text("".join(x + "\n" for x in lines[:-1]), encoding="utf-8")


def run_model(model: str, out_dir: Path = OUT_DIR) -> Path:
    from llmlab.evals import pilot

    commit = check_registered()
    run_dir = out_dir / model
    run_dir.mkdir(parents=True, exist_ok=True)
    prepare_resume(run_dir)
    (run_dir / "registration.json").write_text(json.dumps({"protocol": PROTOCOL, "commit": commit}), encoding="utf-8")
    pilot.run(model, list(N_ITEMS), max(N_ITEMS.values()), THINKING[model], out_dir=run_dir,
              quantization=QUANTIZATION, pool="confirmatory", items_for=load_items)
    pilot.summarize_run(run_dir)
    return run_dir


def model_complete(model: str, out_dir: Path = OUT_DIR) -> tuple[bool, str]:
    """Every registered item has exactly one record."""
    for key in N_ITEMS:
        try:
            got = [r["item_id"] for r in read_jsonl(out_dir / model / f"{key}.jsonl")]
        except ValueError:
            return False, f"{model}/{key}: unreadable record"
        want = record_ids(key)
        if sorted(got) != sorted(want):
            return False, f"{model}/{key}: {len(set(got) & set(want))} of {len(want)} registered items"
    return True, f"{out_dir / model}: all {sum(N_ITEMS.values())} registered items"


# ------------------------------------------------------------------ analysis
def correct(rec: dict[str, Any], mode: str) -> bool:
    """A generation error counts as not correct."""
    return rec["status"] == "ok" and rec["scores"][mode]["outcome"] == "correct"


def compare(recs_a: list[dict[str, Any]], recs_b: list[dict[str, Any]], mode: str) -> dict[str, Any]:
    import numpy as np

    a, b = ({r["item_id"]: correct(r, mode) for r in recs} for recs in (recs_a, recs_b))
    if a.keys() != b.keys():
        raise ValueError("the two models were not scored on the same items")
    ids = sorted(a)
    d = np.array([int(b[i]) - int(a[i]) for i in ids])
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    boot = d[rng.integers(0, len(d), (N_BOOTSTRAP, len(d)))].mean(axis=1)
    only_a, only_b = int((d < 0).sum()), int((d > 0).sum())
    return {"n": len(ids), "accuracy_a": sum(a.values()) / len(ids), "accuracy_b": sum(b.values()) / len(ids),
            "difference_b_minus_a": float(d.mean()),
            "difference_ci95": [float(x) for x in np.percentile(boot, [2.5, 97.5])],
            "only_a_correct": only_a, "only_b_correct": only_b, "p_mcnemar": mcnemar_exact(only_a, only_b)}


def decide(difference: float, p_holm: float, direction: int) -> str:
    if p_holm >= ALPHA:
        return "no difference detected"
    if direction == 0:
        return "B higher" if difference > 0 else "A higher"
    return "supported" if difference * direction > 0 else "contradicted"


def analyse(out_dir: Path = OUT_DIR) -> dict[str, Any]:
    for model in (MODEL_A, MODEL_B):
        ok, why = model_complete(model, out_dir)
        if not ok:
            raise RuntimeError(f"no interim analysis: {why}")
    result: dict[str, Any] = {"protocol": PROTOCOL, "model_a": MODEL_A, "model_b": MODEL_B, "alpha": ALPHA,
                              "primary": {}, "secondary_strict": {}, "latency_s_median": {}}
    for key in N_ITEMS:
        recs = {m: read_jsonl(out_dir / m / f"{key}.jsonl") for m in (MODEL_A, MODEL_B)}
        errors = {m: sum(r["status"] != "ok" for r in rs) for m, rs in recs.items()}
        primary = compare(recs[MODEL_A], recs[MODEL_B], "normalized")
        primary["n_errors"] = errors
        primary["evaluable"] = max(errors.values()) <= MAX_ERROR_RATE * N_ITEMS[key]
        result["primary"][key] = primary
        result["secondary_strict"][key] = compare(recs[MODEL_A], recs[MODEL_B], "strict")
        result["latency_s_median"][key] = {m: sorted(r["latency_s"] for r in rs)[len(rs) // 2]
                                           for m, rs in recs.items()}
    # A dataset that is not evaluable keeps its place in the family (p = 1), so Holm is never loosened.
    keys = list(N_ITEMS)
    p = [result["primary"][k]["p_mcnemar"] if result["primary"][k]["evaluable"] else 1.0 for k in keys]
    for key, p_holm in zip(keys, holm_bonferroni(p)):
        r = result["primary"][key]
        r["hypothesis"], direction = PREDICTION[key]
        r["p_holm"] = p_holm
        r["decision"] = decide(r["difference_b_minus_a"], p_holm, direction) if r["evaluable"] else "not evaluable"
    (out_dir / "analysis.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("check")
    sub.add_parser("run").add_argument("--model", required=True, choices=(MODEL_A, MODEL_B))
    sub.add_parser("analyse")
    args = ap.parse_args(argv)
    if args.cmd == "check":
        commit = check_registered()
        print(json.dumps({"registered_at": commit, "items_loaded": {k: len(load_items(k)) for k in N_ITEMS},
                          "progress": {m: model_complete(m)[1] for m in (MODEL_A, MODEL_B)}}, indent=1))
    elif args.cmd == "run":
        run_model(args.model)
    else:
        for key, r in analyse()["primary"].items():
            print(f"{r['hypothesis']} {key}: {MODEL_A} {r['accuracy_a']:.1%}, {MODEL_B} {r['accuracy_b']:.1%}, "
                  f"difference {r['difference_b_minus_a']:+.1%}, Holm p = {r['p_holm']:.4f}: {r['decision']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
