
import argparse
import json
import random
import sys
import time
from pathlib import Path

import pandas as pd
import torch

ROOT = Path(__file__).resolve().parent.parent

sys.path.insert(0, str(ROOT / "src"))

from model_comparison import load_model, MODELS
from scorer import score_response


DATASET = ROOT / "datasets" / "evaluation_dataset.jsonl"

RESULTS = ROOT / "results" / "quality"

MAX_NEW_TOKENS = 128
RANDOM_SEED = 42


def load_dataset():

    with DATASET.open(encoding="utf-8") as file:

        return [
            json.loads(line)
            for line in file
            if line.strip()
        ]


def build_messages(item):

    method = item["scoring"]

    instructions = {
        "exact": "Return only the answer without explanation.",
        "numeric": "Return only the numerical answer without units or explanation.",
        "choice": "Return only the correct option letter: A, B, C or D.",
        "case_sensitive": "Follow the instruction exactly. Do not add commentary.",
    }

    return [
        {
            "role": "system",
            "content": (
                "You are a concise question-answering assistant. "
                + instructions[method]
            ),
        },
        {
            "role": "user",
            "content": item["question"],
        },
    ]


@torch.inference_mode()
def generate_answer(tokenizer, model, item):

    text = tokenizer.apply_chat_template(
        build_messages(item),
        tokenize=False,
        add_generation_prompt=True,
    )

    inputs = tokenizer(
        text,
        return_tensors="pt",
        add_special_tokens=False,
    ).to("cuda")

    input_tokens = inputs["input_ids"].shape[1]

    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()

    start = time.perf_counter()

    outputs = model.generate(
        **inputs,
        max_new_tokens=MAX_NEW_TOKENS,
        do_sample=False,
        use_cache=True,
    )

    torch.cuda.synchronize()

    latency = time.perf_counter() - start

    generated = outputs[0, input_tokens:]

    output_tokens = generated.numel()

    response = tokenizer.decode(
        generated,
        skip_special_tokens=True,
    ).strip()

    return {
        "response": response,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "latency_seconds": latency,
        "tokens_per_second": output_tokens / latency,
        "peak_allocated_mib": (
            torch.cuda.max_memory_allocated() / 1024**2
        ),
        "reached_token_limit": (
            output_tokens >= MAX_NEW_TOKENS
        ),
    }


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--model",
        choices=MODELS.keys(),
        required=True,
    )

    parser.add_argument(
        "--mode",
        choices=["fp16", "int8", "nf4", "nf4_double"],
        default="nf4",
    )

    parser.add_argument(
        "--validation",
        action="store_true",
    )

    args = parser.parse_args()

    RESULTS.mkdir(
        parents=True,
        exist_ok=True,
    )

    dataset = load_dataset()

    if args.validation:

        selected = {}

        for item in dataset:

            selected.setdefault(
                item["category"],
                item,
            )

        dataset = list(selected.values())

    random.Random(RANDOM_SEED).shuffle(dataset)

    suffix = (
        "validation"
        if args.validation
        else "full"
    )

    prefix = (
        f"quality_{args.model}_{args.mode}_{suffix}"
    )

    output_path = RESULTS / f"{prefix}.csv"

    summary_path = RESULTS / f"{prefix}_summary.csv"

    memory_path = RESULTS / f"{prefix}_memory.csv"

    print("===== MODEL QUALITY EVALUATION =====")
    print("Model:", args.model)
    print("Precision:", args.mode)
    print("Questions:", len(dataset))

    tokenizer, model, metadata = load_model(
        MODELS[args.model],
        args.mode,
    )

    pd.DataFrame([metadata]).to_csv(
        memory_path,
        index=False,
    )

    print("\n===== WARM-UP =====")

    warmup = {
        "question": "What is 2 plus 2?",
        "scoring": "numeric",
    }

    generate_answer(
        tokenizer,
        model,
        warmup,
    )

    records = []

    print("\n===== EVALUATION STARTED =====")

    for index, item in enumerate(dataset, start=1):

        result = generate_answer(
            tokenizer,
            model,
            item,
        )

        scoring = score_response(
            result["response"],
            item["expected_answer"],
            item["scoring"],
        )

        record = {
            **item,
            **result,
            **scoring,
            "model": MODELS[args.model],
            "configuration": args.mode,
            "experiment_id": index,
            "random_seed": RANDOM_SEED,
            "max_new_tokens": MAX_NEW_TOKENS,
        }

        records.append(record)

        pd.DataFrame(records).to_csv(
            output_path,
            index=False,
        )

        status = (
            "PASS"
            if scoring["correct"]
            else "FAIL"
        )

        print(
            f"{index:02d}/{len(dataset)}"
            f" | {item['category']}"
            f" | {status}"
            f" | {result['latency_seconds']:.3f}s"
        )

        print(
            "  Expected:",
            item["expected_answer"],
        )

        print(
            "  Generated:",
            repr(result["response"]),
        )

    df = pd.DataFrame(records)

    summary = df.groupby("category").agg(
        questions=("id", "count"),
        correct=("score", "sum"),
        accuracy=("score", "mean"),
        mean_latency=("latency_seconds", "mean"),
        mean_throughput=("tokens_per_second", "mean"),
        total_tokens=("output_tokens", "sum"),
        total_latency=("latency_seconds", "sum"),
        peak_vram_mib=("peak_allocated_mib", "max"),
        token_limit_rate=("reached_token_limit", "mean"),
    )

    summary["accuracy_percent"] = (
        summary["accuracy"] * 100
    )

    summary["aggregate_throughput"] = (
        summary["total_tokens"]
        / summary["total_latency"]
    )

    summary.to_csv(summary_path)

    print("\n===== CATEGORY SUMMARY =====")
    print(summary.round(3).to_string())

    print("\n===== OVERALL RESULTS =====")
    print("Questions:", len(df))
    print("Correct:", df["score"].sum())
    print(f"Accuracy: {df['score'].mean() * 100:.2f}%")

    print(
        "Aggregate throughput:",
        round(
            df["output_tokens"].sum()
            / df["latency_seconds"].sum(),
            2,
        ),
        "tokens/s",
    )

    print("\n===== OUTPUT FILES =====")
    print(output_path)
    print(summary_path)
    print(memory_path)

    print("\nEvaluation completed successfully.")


if __name__ == "__main__":

    main()
