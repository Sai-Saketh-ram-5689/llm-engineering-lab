
import time
import random
from pathlib import Path
from datetime import datetime

import pandas as pd
import torch

from inference import load_model, MODEL_ID, DEVICE


# ==========================================
# EXPERIMENT CONFIGURATION
# ==========================================

PROMPTS = {
    "knowledge": (
        "Explain artificial intelligence in three sentences."
    ),
    "technical": (
        "Explain the difference between LoRA and QLoRA fine-tuning."
    ),
    "coding": (
        "Write a Python function to calculate cosine similarity "
        "using PyTorch."
    ),
    "reasoning": (
        "A model has 500 million parameters stored in FP16. "
        "Calculate the approximate memory required to store its weights."
    ),
}

WARMUP_RUNS = 2
REPETITIONS = 5
MAX_NEW_TOKENS = 128
RANDOM_SEED = 42

RESULTS_DIR = (
    Path(__file__).resolve().parent.parent / "results"
)


# ==========================================
# INFERENCE BENCHMARK
# ==========================================

@torch.inference_mode()
def benchmark_prompt(
    tokenizer,
    model,
    prompt,
    use_cache=True,
):

    messages = [
        {
            "role": "system",
            "content": "You are an AI engineering assistant.",
        },
        {
            "role": "user",
            "content": prompt,
        },
    ]

    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )

    inputs = tokenizer(
        text,
        return_tensors="pt",
        add_special_tokens=False,
    ).to(DEVICE)

    input_tokens = inputs["input_ids"].shape[1]

    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()

    started_at = datetime.now().astimezone().isoformat(
        timespec="milliseconds"
    )

    start = time.perf_counter()

    outputs = model.generate(
        **inputs,
        max_new_tokens=MAX_NEW_TOKENS,
        do_sample=False,
        use_cache=use_cache,
    )

    torch.cuda.synchronize()

    latency = time.perf_counter() - start

    ended_at = datetime.now().astimezone().isoformat(
        timespec="milliseconds"
    )

    generated = outputs[0, input_tokens:]
    output_tokens = generated.numel()

    peak_allocated = (
        torch.cuda.max_memory_allocated() / 1024**3
    )

    peak_reserved = (
        torch.cuda.max_memory_reserved() / 1024**3
    )

    response = tokenizer.decode(
        generated,
        skip_special_tokens=True,
    )

    return {
        "model": MODEL_ID,
        "gpu": torch.cuda.get_device_name(0),
        "torch_version": str(torch.__version__),
        "precision": str(next(model.parameters()).dtype),
        "use_cache": use_cache,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "max_new_tokens": MAX_NEW_TOKENS,
        "reached_token_limit": (
            output_tokens >= MAX_NEW_TOKENS
        ),
        "latency_seconds": latency,
        "tokens_per_second": output_tokens / latency,
        "peak_allocated_gib": peak_allocated,
        "peak_reserved_gib": peak_reserved,
        "started_at": started_at,
        "ended_at": ended_at,
        "response": response,
    }


# ==========================================
# MAIN EXPERIMENT PIPELINE
# ==========================================

def main():

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("===== RANDOMIZED LLM BENCHMARK =====")
    print(f"Random seed: {RANDOM_SEED}")
    print(f"Repetitions: {REPETITIONS}")
    print(f"Maximum new tokens: {MAX_NEW_TOKENS}")

    tokenizer, model = load_model()

    # --------------------------------------
    # GPU WARM-UP
    # --------------------------------------

    print("\n===== GPU WARM-UP =====")

    for run in range(WARMUP_RUNS):

        benchmark_prompt(
            tokenizer,
            model,
            "Explain machine learning.",
        )

        print(f"Warm-up {run + 1} completed")

    # --------------------------------------
    # RANDOMIZED EXPERIMENT PLAN
    # --------------------------------------

    records = []

    experiment_plan = [
        (category, prompt, run + 1)
        for category, prompt in PROMPTS.items()
        for run in range(REPETITIONS)
    ]

    random.Random(RANDOM_SEED).shuffle(
        experiment_plan
    )

    total_experiments = len(experiment_plan)

    print("\n===== BENCHMARK STARTED =====")
    print(f"Total experiments: {total_experiments}")

    # --------------------------------------
    # EXECUTE EXPERIMENTS
    # --------------------------------------

    for experiment_id, (category, prompt, run) in enumerate(
        experiment_plan,
        start=1,
    ):

        result = benchmark_prompt(
            tokenizer,
            model,
            prompt,
        )

        result["category"] = category
        result["prompt"] = prompt
        result["run"] = run
        result["experiment_id"] = experiment_id
        result["random_seed"] = RANDOM_SEED

        records.append(result)

        print(
            f"Experiment {experiment_id:02d}/"
            f"{total_experiments} | "
            f"{category} | Run {run} | "
            f"{result['latency_seconds']:.3f}s | "
            f"{result['tokens_per_second']:.2f} tokens/s"
        )

    # --------------------------------------
    # SAVE RAW RESULTS
    # --------------------------------------

    df = pd.DataFrame(records)

    output_path = (
        RESULTS_DIR / "randomized_fp16.csv"
    )

    df.to_csv(output_path, index=False)

    # --------------------------------------
    # STATISTICAL ANALYSIS
    # --------------------------------------

    summary = df.groupby("category").agg(
        experiments=("latency_seconds", "count"),
        mean_latency=("latency_seconds", "mean"),
        median_latency=("latency_seconds", "median"),
        std_latency=("latency_seconds", "std"),
        min_latency=("latency_seconds", "min"),
        max_latency=("latency_seconds", "max"),
        mean_throughput=("tokens_per_second", "mean"),
        std_throughput=("tokens_per_second", "std"),
        mean_peak_vram=("peak_allocated_gib", "mean"),
        token_limit_rate=("reached_token_limit", "mean"),
    )

    summary["throughput_cv_percent"] = (
        summary["std_throughput"]
        / summary["mean_throughput"]
        * 100
    )

    summary_path = (
        RESULTS_DIR / "randomized_fp16_summary.csv"
    )

    summary.to_csv(summary_path)

    # --------------------------------------
    # DISPLAY RESULTS
    # --------------------------------------

    print("\n===== BENCHMARK SUMMARY =====")
    print(summary.round(3).to_string())

    total_tokens = df["output_tokens"].sum()
    total_latency = df["latency_seconds"].sum()

    print("\n===== OVERALL PERFORMANCE =====")

    print(f"Completed experiments: {len(df)}")
    print(f"Total generated tokens: {total_tokens}")
    print(f"Total generation time: {total_latency:.3f}s")

    print(
        f"Average throughput: "
        f"{df['tokens_per_second'].mean():.2f} tokens/s"
    )

    print(
        f"Aggregate throughput: "
        f"{total_tokens / total_latency:.2f} tokens/s"
    )

    print("\n===== OUTPUT FILES =====")
    print("Raw results:", output_path)
    print("Summary:", summary_path)

    print("\nBenchmark completed successfully.")


if __name__ == "__main__":
    main()
