
import gc
import random
import time

import pandas as pd
import torch

from inference import load_model, DEVICE, MODEL_ID
from benchmark import RESULTS_DIR, RANDOM_SEED
from ttft_benchmark import TimingStreamer


# ==========================================
# EXPERIMENT CONFIGURATION
# ==========================================

VALIDATION_MODE = False

if VALIDATION_MODE:
    CONTEXT_LENGTHS = [
        128, 256, 512, 1024, 2048
    ]
    REPETITIONS = 1
else:
    CONTEXT_LENGTHS = [
        128,
        256,
        512,
        1024,
        2048,
        2560,
        3072,
        3584,
        4096,
    ]
    REPETITIONS = 3

OUTPUT_TOKENS = 64
KV_BYTES_PER_TOKEN = 12288

# ==========================================
# INPUT CONSTRUCTION
# ==========================================

def build_inputs(tokenizer, context_length):

    source_text = (
        "Artificial intelligence enables computers "
        "to learn patterns from data. Machine learning "
        "models use mathematical optimization to improve "
        "their predictions. Neural networks consist of "
        "multiple layers that transform representations. "
        "Transformer models use attention mechanisms "
        "to process sequential information. "
    )

    source_ids = tokenizer.encode(
        source_text,
        add_special_tokens=False,
    )

    repetitions = (
        context_length // len(source_ids)
    ) + 1

    token_ids = (
        source_ids * repetitions
    )[:context_length]

    input_ids = torch.tensor(
        [token_ids],
        dtype=torch.long,
        device=DEVICE,
    )

    return {
        "input_ids": input_ids,
        "attention_mask": torch.ones_like(input_ids),
    }


# ==========================================
# GPU MEMORY DIAGNOSTICS
# ==========================================

def print_gpu_memory():

    free, total = torch.cuda.mem_get_info()

    print(
        f"Free VRAM: {free / 1024**2:.2f} MiB | "
        f"Allocated: "
        f"{torch.cuda.memory_allocated() / 1024**2:.2f} MiB | "
        f"Reserved: "
        f"{torch.cuda.memory_reserved() / 1024**2:.2f} MiB"
    )


# ==========================================
# CONTEXT BENCHMARK
# ==========================================

@torch.inference_mode()
def benchmark_context(
    tokenizer,
    model,
    context_length,
):

    inputs = build_inputs(
        tokenizer,
        context_length,
    )

    streamer = TimingStreamer()

    torch.cuda.synchronize()

    initial_memory = torch.cuda.memory_allocated()

    torch.cuda.reset_peak_memory_stats()

    start = time.perf_counter()

    outputs = model.generate(
        **inputs,
        max_new_tokens=OUTPUT_TOKENS,
        min_new_tokens=OUTPUT_TOKENS,
        do_sample=False,
        use_cache=True,
        streamer=streamer,
    )

    torch.cuda.synchronize()

    end = time.perf_counter()

    timestamps = streamer.timestamps

    generated = outputs[0, context_length:]
    output_tokens = generated.numel()

    if output_tokens != OUTPUT_TOKENS:
        raise RuntimeError(
            "Unexpected output token count."
        )

    if len(timestamps) != output_tokens:
        raise RuntimeError(
            "Token timestamp count mismatch."
        )

    ttft = timestamps[0] - start

    decode_time = (
        timestamps[-1] - timestamps[0]
    )

    latency = end - start

    peak_memory = torch.cuda.max_memory_allocated()

    return {
        "model": MODEL_ID,
        "gpu": torch.cuda.get_device_name(0),
        "precision": str(
            next(model.parameters()).dtype
        ),
        "attention_implementation": (
            model.config._attn_implementation
        ),
        "context_length": context_length,
        "output_tokens": output_tokens,
        "ttft_ms": ttft * 1000,
        "tpot_ms": (
            decode_time / (output_tokens - 1)
        ) * 1000,
        "decode_throughput": (
            (output_tokens - 1) / decode_time
        ),
        "latency_seconds": latency,
        "tokens_per_second": (
            output_tokens / latency
        ),
        "initial_memory_mib": (
            initial_memory / 1024**2
        ),
        "peak_allocated_mib": (
            peak_memory / 1024**2
        ),
        "additional_peak_memory_mib": (
            (peak_memory - initial_memory)
            / 1024**2
        ),
        "peak_reserved_mib": (
            torch.cuda.max_memory_reserved()
            / 1024**2
        ),
        "theoretical_input_kv_mib": (
            context_length
            * KV_BYTES_PER_TOKEN
            / 1024**2
        ),
        "status": "success",
    }


# ==========================================
# MAIN EXPERIMENT
# ==========================================

def main():

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    mode = (
        "validation"
        if VALIDATION_MODE
        else "full"
    )

    output_path = (
        RESULTS_DIR / f"context_scaling_{mode}.csv"
    )

    summary_path = (
        RESULTS_DIR
        / f"context_scaling_{mode}_summary.csv"
    )

    print("===== CONTEXT SCALING BENCHMARK =====")

    print(f"Mode: {mode}")
    print(f"Context lengths: {CONTEXT_LENGTHS}")
    print(f"Repetitions: {REPETITIONS}")

    tokenizer, model = load_model()

    # Attention backend diagnostics

    print("\n===== ATTENTION BACKEND =====")

    print(
        "Attention implementation:",
        model.config._attn_implementation,
    )

    print(
        "Flash SDPA enabled:",
        torch.backends.cuda.flash_sdp_enabled(),
    )

    print(
        "Memory-efficient SDPA enabled:",
        torch.backends.cuda.mem_efficient_sdp_enabled(),
    )

    print(
        "Math SDPA enabled:",
        torch.backends.cuda.math_sdp_enabled(),
    )

    print("\n===== INITIAL GPU MEMORY =====")

    print_gpu_memory()

    # Warm-up

    print("\n===== GPU WARM-UP =====")

    for run in range(2):

        benchmark_context(
            tokenizer,
            model,
            128,
        )

        print(f"Warm-up {run + 1} completed")

    # Build experiment plan

    plan = [
        (length, run + 1)
        for length in CONTEXT_LENGTHS
        for run in range(REPETITIONS)
    ]

    if not VALIDATION_MODE:
        random.Random(RANDOM_SEED).shuffle(plan)

    records = []

    print("\n===== EXPERIMENTS STARTED =====")

    for experiment_id, (
        context_length,
        run,
    ) in enumerate(plan, start=1):

        print(
            f"\nStarting experiment "
            f"{experiment_id}/{len(plan)} | "
            f"Context={context_length} | "
            f"Run={run}",
            flush=True,
        )

        print_gpu_memory()

        try:

            result = benchmark_context(
                tokenizer,
                model,
                context_length,
            )

        except RuntimeError as error:

            error_message = str(error)

            if "out of memory" not in error_message.lower():
                raise

            result = {
                "context_length": context_length,
                "status": "out_of_memory",
                "error": error_message,
            }

        # Record every experiment, including failures.

        result["experiment_id"] = experiment_id
        result["run"] = run
        result["random_seed"] = RANDOM_SEED
        result["mode"] = mode

        records.append(result)

        pd.DataFrame(records).to_csv(
            output_path,
            index=False,
        )

        # Handle failed memory allocations.

        if result["status"] == "out_of_memory":

            print(
                f"Context={context_length} | "
                "CUDA out of memory"
            )

            gc.collect()

            try:
                torch.cuda.empty_cache()
                torch.cuda.synchronize()

            except RuntimeError as recovery_error:

                print(
                    "CUDA recovery failed:",
                    recovery_error,
                )

                print(
                    "Partial results saved. "
                    "Restart the Python process."
                )

                break

            if VALIDATION_MODE:

                print(
                    "Stopping ascending validation "
                    "after first memory failure."
                )

                break

        else:

            print(
                f"Experiment {experiment_id:02d}"
                f"/{len(plan)} | "
                f"Context={context_length} | "
                f"Run={run} | "
                f"TTFT={result['ttft_ms']:.2f} ms | "
                f"Decode="
                f"{result['decode_throughput']:.2f} t/s | "
                f"VRAM="
                f"{result['peak_allocated_mib']:.2f} MiB"
            )

    # ==========================================
    # RESULTS AND SUMMARY
    # ==========================================

    df = pd.DataFrame(records)

    print("\n===== COMPLETION STATUS =====")
    print(df["status"].value_counts())

    successful = df[
        df["status"] == "success"
    ]

    if successful.empty:

        print("No successful experiments.")
        print("Raw results:", output_path)

        return

    summary = successful.groupby(
        "context_length"
    ).agg(
        experiments=("ttft_ms", "count"),
        mean_ttft_ms=("ttft_ms", "mean"),
        median_ttft_ms=("ttft_ms", "median"),
        std_ttft_ms=("ttft_ms", "std"),
        mean_tpot_ms=("tpot_ms", "mean"),
        mean_decode_throughput=(
            "decode_throughput", "mean"
        ),
        mean_latency=(
            "latency_seconds", "mean"
        ),
        mean_peak_vram_mib=(
            "peak_allocated_mib", "mean"
        ),
        max_peak_vram_mib=(
            "peak_allocated_mib", "max"
        ),
        mean_additional_memory_mib=(
            "additional_peak_memory_mib", "mean"
        ),
        theoretical_kv_mib=(
            "theoretical_input_kv_mib", "mean"
        ),
    )

    summary.to_csv(summary_path)

    print("\n===== CONTEXT SCALING SUMMARY =====")
    print(summary.round(3).to_string())

    print("\n===== OUTPUT FILES =====")
    print("Raw results:", output_path)
    print("Summary:", summary_path)

    print("\nContext scaling benchmark finished.")


if __name__ == "__main__":
    main()
