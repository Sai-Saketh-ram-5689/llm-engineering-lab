
import argparse
import gc
import random
import time

import bitsandbytes as bnb
import pandas as pd
import torch

from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
)

import benchmark

from benchmark import (
    PROMPTS,
    RESULTS_DIR,
    RANDOM_SEED,
    benchmark_prompt,
)

from quantization_benchmark import (
    get_quantization_config,
)


MODELS = {
    "0.5b": "Qwen/Qwen2.5-0.5B-Instruct",
    "1.5b": "Qwen/Qwen2.5-1.5B-Instruct",
}

CONFIGURATIONS = [
    "fp16",
    "int8",
    "nf4",
    "nf4_double",
]

DTYPE = torch.float16
REPETITIONS = 3
WARMUP_RUNS = 2


def cleanup():

    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()


def print_gpu_memory():

    free, total = torch.cuda.mem_get_info()

    print(
        f"Free VRAM: {free / 1024**2:.2f} MiB"
    )

    print(
        f"Total VRAM: {total / 1024**2:.2f} MiB"
    )

    print(
        f"Allocated: "
        f"{torch.cuda.memory_allocated() / 1024**2:.2f} MiB"
    )


def load_model(model_id, mode):

    cleanup()

    print("\n===== GPU MEMORY BEFORE LOADING =====")
    print_gpu_memory()

    tokenizer = AutoTokenizer.from_pretrained(
        model_id,
        token=False,
        local_files_only=True,
    )

    quant_config = get_quantization_config(mode)

    kwargs = {
        "dtype": DTYPE,
        "device_map": {"": 0},
        "token": False,
        "local_files_only": True,
        "low_cpu_mem_usage": True,
    }

    if quant_config is not None:

        kwargs["quantization_config"] = quant_config

    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()

    start = time.perf_counter()

    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        **kwargs,
    )

    model.eval()

    model.generation_config.do_sample = False
    model.generation_config.temperature = None
    model.generation_config.top_p = None
    model.generation_config.top_k = None

    torch.cuda.synchronize()

    load_time = time.perf_counter() - start

    int8_layers = sum(
        isinstance(m, bnb.nn.Linear8bitLt)
        for m in model.modules()
    )

    int4_layers = sum(
        isinstance(m, bnb.nn.Linear4bit)
        for m in model.modules()
    )

    if mode == "int8" and int8_layers == 0:
        raise RuntimeError("No INT8 layers detected.")

    if mode in ["nf4", "nf4_double"] and int4_layers == 0:
        raise RuntimeError("No INT4 layers detected.")

    metadata = {
        "model": model_id,
        "configuration": mode,
        "gpu": torch.cuda.get_device_name(0),
        "torch_version": str(torch.__version__),
        "bnb_version": bnb.__version__,
        "load_time_seconds": load_time,
        "model_allocated_mib": (
            torch.cuda.memory_allocated() / 1024**2
        ),
        "model_reserved_mib": (
            torch.cuda.memory_reserved() / 1024**2
        ),
        "loading_peak_mib": (
            torch.cuda.max_memory_allocated() / 1024**2
        ),
        "model_footprint_mib": (
            model.get_memory_footprint() / 1024**2
        ),
        "int8_layers": int8_layers,
        "int4_layers": int4_layers,
        "hidden_size": model.config.hidden_size,
        "num_hidden_layers": model.config.num_hidden_layers,
        "num_attention_heads": model.config.num_attention_heads,
        "num_key_value_heads": model.config.num_key_value_heads,
    }

    print("\n===== MODEL LOADED =====")

    for key, value in metadata.items():

        if isinstance(value, float):
            print(f"{key}: {value:.3f}")
        else:
            print(f"{key}: {value}")

    print("\n===== GPU MEMORY AFTER LOADING =====")
    print_gpu_memory()

    return tokenizer, model, metadata


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--model",
        choices=MODELS.keys(),
        required=True,
    )

    parser.add_argument(
        "--mode",
        choices=CONFIGURATIONS,
        required=True,
    )

    parser.add_argument(
        "--validation",
        action="store_true",
    )

    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=128,
    )

    args = parser.parse_args()

    if args.max_new_tokens < 1:
        parser.error("--max-new-tokens must be positive")

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable.")

    model_id = MODELS[args.model]

    # Override only within this Python process.
    benchmark.MODEL_ID = model_id
    benchmark.MAX_NEW_TOKENS = args.max_new_tokens

    suffix = (
        "validation"
        if args.validation
        else "full"
    )

    prefix = (
        f"comparison_{args.model}_{args.mode}"
        f"_{args.max_new_tokens}_{suffix}"
    )

    output_path = RESULTS_DIR / f"{prefix}.csv"

    memory_path = RESULTS_DIR / f"{prefix}_memory.csv"

    summary_path = RESULTS_DIR / f"{prefix}_summary.csv"

    print("===== MULTI-MODEL BENCHMARK =====")
    print("Model:", model_id)
    print("Configuration:", args.mode)
    print("Validation:", args.validation)
    print("Output budget:", args.max_new_tokens)

    tokenizer = None
    model = None
    records = []

    try:

        tokenizer, model, metadata = load_model(
            model_id,
            args.mode,
        )

        pd.DataFrame([metadata]).to_csv(
            memory_path,
            index=False,
        )

        print("\n===== WARM-UP =====")

        warmups = (
            1 if args.validation else WARMUP_RUNS
        )

        for run in range(warmups):

            benchmark_prompt(
                tokenizer,
                model,
                "Explain machine learning.",
                use_cache=True,
            )

            print(f"Warm-up {run + 1} completed")

        repetitions = (
            1 if args.validation else REPETITIONS
        )

        plan = [
            (category, prompt, run + 1)
            for category, prompt in PROMPTS.items()
            for run in range(repetitions)
        ]

        random.Random(RANDOM_SEED).shuffle(plan)

        print("\n===== BENCHMARK STARTED =====")

        for experiment_id, (
            category,
            prompt,
            run,
        ) in enumerate(plan, start=1):

            print(
                f"Starting {experiment_id}/{len(plan)}"
                f" | {category} | Run {run}",
                flush=True,
            )

            result = benchmark_prompt(
                tokenizer,
                model,
                prompt,
                use_cache=True,
            )

            result.update(metadata)

            result["category"] = category
            result["prompt"] = prompt
            result["run"] = run
            result["experiment_id"] = experiment_id
            result["random_seed"] = RANDOM_SEED
            result["status"] = "success"

            records.append(result)

            pd.DataFrame(records).to_csv(
                output_path,
                index=False,
            )

            print(
                f"Latency: "
                f"{result['latency_seconds']:.3f}s"
                f" | Throughput: "
                f"{result['tokens_per_second']:.2f} t/s"
                f" | Output: "
                f"{result['output_tokens']} tokens"
            )

        df = pd.DataFrame(records)

        summary = df.groupby("category").agg(
            experiments=("latency_seconds", "count"),
            mean_latency=("latency_seconds", "mean"),
            median_latency=("latency_seconds", "median"),
            mean_throughput=("tokens_per_second", "mean"),
            std_throughput=("tokens_per_second", "std"),
            total_tokens=("output_tokens", "sum"),
            total_latency=("latency_seconds", "sum"),
            mean_peak_vram=("peak_allocated_gib", "mean"),
            token_limit_rate=("reached_token_limit", "mean"),
        )

        summary["aggregate_throughput"] = (
            summary["total_tokens"]
            / summary["total_latency"]
        )

        summary.to_csv(summary_path)

        print("\n===== BENCHMARK SUMMARY =====")
        print(summary.round(3).to_string())

        print("\n===== OVERALL PERFORMANCE =====")
        print("Completed experiments:", len(df))
        print("Total tokens:", df["output_tokens"].sum())

        print(
            "Aggregate throughput:",
            round(
                df["output_tokens"].sum()
                / df["latency_seconds"].sum(),
                3,
            ),
            "tokens/s",
        )

        print("\n===== OUTPUT FILES =====")
        print(output_path)
        print(memory_path)
        print(summary_path)

    except RuntimeError as error:

        if "out of memory" in str(error).lower():

            print("\nCUDA OUT OF MEMORY")
            print(error)
            print("Completed experiments:", len(records))
            print("Any completed runs have been saved.")

        raise

    finally:

        del model
        del tokenizer

        gc.collect()

        try:
            torch.cuda.empty_cache()
        except RuntimeError as error:
            print("CUDA cleanup warning:", error)


if __name__ == "__main__":
    main()
