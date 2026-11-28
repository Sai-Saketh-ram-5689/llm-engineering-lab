
import random

import pandas as pd

from inference import load_model

from benchmark import (
    benchmark_prompt,
    PROMPTS,
    RESULTS_DIR,
    REPETITIONS,
    WARMUP_RUNS,
    RANDOM_SEED,
)


def main():

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    print("===== KV CACHE BENCHMARK =====")

    tokenizer, model = load_model()

    # Warm up both cache configurations
    print("\n===== GPU WARM-UP =====")

    for use_cache in [True, False]:

        for run in range(WARMUP_RUNS):

            benchmark_prompt(
                tokenizer,
                model,
                "Explain machine learning.",
                use_cache=use_cache,
            )

            print(
                f"Cache={use_cache} | "
                f"Warm-up {run + 1} completed"
            )

    # Build matched experiment pairs
    pairs = [
        (category, prompt, run + 1)
        for category, prompt in PROMPTS.items()
        for run in range(REPETITIONS)
    ]

    rng = random.Random(RANDOM_SEED)
    rng.shuffle(pairs)

    experiment_plan = []

    for category, prompt, run in pairs:

        cache_modes = [True, False]
        rng.shuffle(cache_modes)

        for use_cache in cache_modes:

            experiment_plan.append(
                (category, prompt, run, use_cache)
            )

    records = []
    total = len(experiment_plan)

    print("\n===== EXPERIMENTS STARTED =====")
    print(f"Total experiments: {total}")

    for experiment_id, (
        category,
        prompt,
        run,
        use_cache,
    ) in enumerate(experiment_plan, start=1):

        result = benchmark_prompt(
            tokenizer,
            model,
            prompt,
            use_cache=use_cache,
        )

        result["category"] = category
        result["prompt"] = prompt
        result["run"] = run
        result["experiment_id"] = experiment_id
        result["random_seed"] = RANDOM_SEED

        records.append(result)

        print(
            f"Experiment {experiment_id:02d}/{total} | "
            f"{category} | "
            f"Run {run} | "
            f"Cache={use_cache} | "
            f"{result['latency_seconds']:.3f}s | "
            f"{result['tokens_per_second']:.2f} tokens/s"
        )

    # Save raw experimental results
    df = pd.DataFrame(records)

    output_path = RESULTS_DIR / "kv_cache_benchmark.csv"

    df.to_csv(output_path, index=False)

    # Compare cache configurations
    summary = df.groupby("use_cache").agg(
        experiments=("latency_seconds", "count"),
        total_tokens=("output_tokens", "sum"),
        total_latency=("latency_seconds", "sum"),
        mean_latency=("latency_seconds", "mean"),
        median_latency=("latency_seconds", "median"),
        std_latency=("latency_seconds", "std"),
        mean_throughput=("tokens_per_second", "mean"),
        std_throughput=("tokens_per_second", "std"),
        mean_peak_vram=("peak_allocated_gib", "mean"),
        max_peak_vram=("peak_allocated_gib", "max"),
        token_limit_rate=("reached_token_limit", "mean"),
    )

    summary["aggregate_throughput"] = (
        summary["total_tokens"]
        / summary["total_latency"]
    )

    summary_path = (
        RESULTS_DIR / "kv_cache_summary.csv"
    )

    summary.to_csv(summary_path)

    # Matched-pair comparison
    paired = df.pivot(
        index=["category", "run"],
        columns="use_cache",
        values="latency_seconds",
    )

    paired = paired.rename(
        columns={
            False: "without_cache_seconds",
            True: "with_cache_seconds",
        }
    )

    paired["latency_speedup"] = (
        paired["without_cache_seconds"]
        / paired["with_cache_seconds"]
    )

    paired_path = (
        RESULTS_DIR / "kv_cache_paired.csv"
    )

    paired.to_csv(paired_path)

    print("\n===== BENCHMARK SUMMARY =====")
    print(summary.round(3).to_string())

    print("\n===== CACHE PERFORMANCE =====")

    cached = summary.loc[True]
    uncached = summary.loc[False]

    speedup = (
        cached["aggregate_throughput"]
        / uncached["aggregate_throughput"]
    )

    latency_reduction = (
        1 - cached["mean_latency"]
        / uncached["mean_latency"]
    ) * 100

    memory_difference = (
        cached["mean_peak_vram"]
        - uncached["mean_peak_vram"]
    ) * 1024

    print(f"Throughput speedup: {speedup:.2f}x")
    print(f"Latency reduction: {latency_reduction:.2f}%")

    print(
        f"Peak allocated VRAM difference: "
        f"{memory_difference:+.2f} MiB"
    )

    print(
        f"Median paired latency speedup: "
        f"{paired['latency_speedup'].median():.2f}x"
    )

    print("\n===== OUTPUT FILES =====")
    print(output_path)
    print(summary_path)
    print(paired_path)

    print("\nKV cache benchmark completed successfully.")


if __name__ == "__main__":
    main()
