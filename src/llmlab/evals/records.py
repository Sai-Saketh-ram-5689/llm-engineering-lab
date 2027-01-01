"""Prediction records (raw output always kept) and accuracy metrics."""

from __future__ import annotations

import math
from collections import Counter
from typing import Any

from llmlab.evals.extract import AMBIGUOUS, CORRECT, FORMAT_FAILURE, INCORRECT, score
from llmlab.evals.ifeval import check_prompt
from llmlab.evals.registry import EvalItem


def wilson_ci(successes: int, n: int, z: float = 1.959964) -> tuple[float, float] | None:
    """Wilson score interval for a proportion (None when n = 0)."""
    if n == 0:
        return None
    p = successes / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


def make_record(item: EvalItem, raw_output: str, model: str, revision: str, generation: dict[str, Any]) -> dict[str, Any]:
    """One prediction record. The raw output is stored verbatim."""
    record: dict[str, Any] = {
        "dataset": item.dataset, "item_id": item.item_id, "prompt_sha": item.prompt_sha,
        "model": model, "model_revision": revision, "generation": generation,
        "raw_output": raw_output, "gold": item.gold,
    }
    if item.task_type == "instruction_following":
        record["ifeval"] = check_prompt(raw_output, item.meta["instruction_id_list"], item.meta["kwargs"])
    else:
        record["scores"] = score(item.task_type, raw_output, item.gold, item.labels, item.choices)
    return record


def summarize(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Accuracy and failure taxonomy per mode; IFEval prompt and instruction levels."""
    out: dict[str, Any] = {"n": len(records)}
    scored = [r for r in records if "scores" in r]
    for mode in ("strict", "normalized"):
        counts = Counter(r["scores"][mode]["outcome"] for r in scored)
        n = len(scored)
        out[mode] = {
            "n": n,
            "accuracy": counts[CORRECT] / n if n else None,
            "accuracy_ci95": wilson_ci(counts[CORRECT], n),
            "correct": counts[CORRECT], "incorrect": counts[INCORRECT],
            "format_failure": counts[FORMAT_FAILURE], "ambiguous": counts[AMBIGUOUS],
            # Accuracy among answers that were extracted, which separates reasoning from formatting.
            "accuracy_given_answer": (counts[CORRECT] / (counts[CORRECT] + counts[INCORRECT]))
            if (counts[CORRECT] + counts[INCORRECT]) else None,
        }
    ife = [r for r in records if "ifeval" in r]
    if ife:
        scorable = [r for r in ife if r["ifeval"]["prompt_scorable"]]
        inst = [i for r in ife for i in r["ifeval"]["instructions"] if i["supported"]]
        out["ifeval"] = {
            "n_prompts": len(ife), "n_prompts_scorable": len(scorable),
            "n_prompts_unscorable": len(ife) - len(scorable),
            "prompt_strict": sum(r["ifeval"]["prompt_strict"] for r in scorable) / len(scorable) if scorable else None,
            "prompt_loose": sum(r["ifeval"]["prompt_loose"] for r in scorable) / len(scorable) if scorable else None,
            "n_instructions_supported": len(inst),
            "instruction_strict": sum(i["strict"] for i in inst) / len(inst) if inst else None,
            "instruction_loose": sum(i["loose"] for i in inst) / len(inst) if inst else None,
            "note": "Port of the reference checkers; see results/evals/ifeval_validation for agreement with "
                    "the reference evaluator. Pilot subsets are not comparable to published IFEval scores.",
        }
    return out
