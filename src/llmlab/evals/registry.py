"""Dataset registry and item adapters (pure functions over raw rows).

Adapters turn a raw dataset row (a dict as stored in the Hub dataset) into
an ``EvalItem`` with chat messages, a gold answer and scoring metadata. They
are tested on synthetic rows; no dataset is downloaded here.
"""

from __future__ import annotations

import hashlib
import json
import string
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import yaml

from llmlab.evals.extract import gsm8k_gold
from llmlab.paths import CONFIG_DIR

DATASET_REGISTRY = CONFIG_DIR / "datasets.yaml"
REQUIRED = ("kind", "repo_id", "revision", "config", "eval_split", "license", "task_type", "protocol")


@dataclass
class EvalItem:
    dataset: str
    item_id: str
    messages: list[dict[str, str]]
    gold: str
    task_type: str
    labels: list[str] | None = None
    choices: list[str] | None = None
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def prompt_sha(self) -> str:
        return hashlib.sha256(json.dumps(self.messages, sort_keys=True).encode()).hexdigest()[:16]


def load_dataset_registry(path: Path = DATASET_REGISTRY) -> dict[str, dict[str, Any]]:
    data = yaml.safe_load(path.read_text(encoding="utf-8"))["datasets"]
    for key, entry in data.items():
        missing = [f for f in REQUIRED if f not in entry]
        if missing:
            raise ValueError(f"dataset {key}: missing fields {missing}")
        if entry["kind"] not in ("benchmark", "generated"):
            raise ValueError(f"dataset {key}: kind must be benchmark or generated")
        if len(str(entry["revision"])) != 40:
            raise ValueError(f"dataset {key}: revision must be a 40-character commit SHA")
        if entry["license"] is None and not entry.get("license_note"):
            raise ValueError(f"dataset {key}: a null license needs a license_note")
    return data


# ------------------------------------------------------------------ prompts
MC_INSTRUCTION = "Answer with the letter of the correct option only."
GSM8K_INSTRUCTION = ("Solve the problem. Think step by step, then finish with a final line of the form "
                     "'The answer is <number>'.")
BOOLQ_INSTRUCTION = "Answer with yes or no only."


def _mc_prompt(question: str, choices: list[str], labels: list[str], context: str | None = None) -> str:
    body = (f"{context.strip()}\n\n" if context else "") + question.strip() + "\n"
    body += "\n".join(f"{label}. {choice}" for label, choice in zip(labels, choices))
    return body + "\n\n" + MC_INSTRUCTION


def adapt_gsm8k(row: dict[str, Any], index: int) -> EvalItem:
    return EvalItem("gsm8k", f"gsm8k-{index}",
                    [{"role": "user", "content": f"{row['question'].strip()}\n\n{GSM8K_INSTRUCTION}"}],
                    gsm8k_gold(row["answer"]), "numeric")


def adapt_arc(row: dict[str, Any], index: int, name: str = "arc") -> EvalItem:
    texts = list(row["choices"]["text"])
    original = [str(x) for x in row["choices"]["label"]]
    labels = list(string.ascii_uppercase[: len(texts)])
    if row["answerKey"] not in original:
        raise ValueError(f"answerKey {row['answerKey']!r} not among labels {original}")
    gold = labels[original.index(str(row["answerKey"]))]
    return EvalItem(name, str(row.get("id", f"{name}-{index}")),
                    [{"role": "user", "content": _mc_prompt(row["question"], texts, labels)}],
                    gold, "multiple_choice", labels, texts, {"original_labels": original})


def adapt_boolq(row: dict[str, Any], index: int) -> EvalItem:
    question = row["question"].strip()
    question = question[0].upper() + question[1:] + ("" if question.endswith("?") else "?")
    content = f"Passage: {row['passage'].strip()}\n\nQuestion: {question}\n\n{BOOLQ_INSTRUCTION}"
    return EvalItem("boolq", f"boolq-{index}", [{"role": "user", "content": content}],
                    "yes" if row["answer"] else "no", "yes_no")


def adapt_hellaswag(row: dict[str, Any], index: int) -> EvalItem:
    endings = [e.strip() for e in row["endings"]]
    labels = list("ABCD")[: len(endings)]
    question = f"Which ending best continues the text?\n\n{row['ctx'].strip()} ..."
    return EvalItem("hellaswag", str(row.get("ind", f"hellaswag-{index}")),
                    [{"role": "user", "content": _mc_prompt(question, endings, labels)}],
                    labels[int(row["label"])], "multiple_choice", labels, endings,
                    {"activity_label": row.get("activity_label")})


def adapt_mmlu(row: dict[str, Any], index: int) -> EvalItem:
    labels = list("ABCD")
    return EvalItem("mmlu", f"mmlu-{row.get('subject', 'x')}-{index}",
                    [{"role": "user", "content": _mc_prompt(row["question"], list(row["choices"]), labels)}],
                    labels[int(row["answer"])], "multiple_choice", labels, list(row["choices"]),
                    {"subject": row.get("subject")})


def adapt_ifeval(row: dict[str, Any], index: int) -> EvalItem:
    return EvalItem("ifeval", str(row.get("key", index)), [{"role": "user", "content": row["prompt"]}],
                    "", "instruction_following",
                    meta={"instruction_id_list": row["instruction_id_list"], "kwargs": row["kwargs"]})


ADAPTERS: dict[str, Callable[[dict[str, Any], int], EvalItem]] = {
    "gsm8k": adapt_gsm8k,
    "arc_easy": lambda r, i: adapt_arc(r, i, "arc_easy"),
    "arc_challenge": lambda r, i: adapt_arc(r, i, "arc_challenge"),
    "boolq": adapt_boolq,
    "hellaswag": adapt_hellaswag,
    "mmlu": adapt_mmlu,
    "ifeval": adapt_ifeval,
}
