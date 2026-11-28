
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
    BitsAndBytesConfig,
)

from inference import MODEL_ID
from benchmark import (
    benchmark_prompt,
    PROMPTS,
    RESULTS_DIR,
    RANDOM_SEED,
)


CONFIGURATIONS = [
    "fp16",
    "int8",
    "nf4",
    "nf4_double",
]

REPETITIONS = 3
WARMUP_RUNS = 2
DTYPE = torch.float16


def get_quantization_config(mode):

    if mode == "fp16":
        return None

    if mode == "int8":

        return BitsAndBytesConfig(
            load_in_8bit=True,
            llm_int8_threshold=6.0,
        )

    if mode in ["nf4", "nf4_double"]:

        return BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=DTYPE,
            bnb_4bit_use_double_quant=(
                mode == "nf4_double"
            ),
        )

    raise ValueError(
        f"Unknown quantization mode: {mode}"
    )


def cleanup():

    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()


def load_quantized_model(mode):

    cleanup()

    print("\n===== LOADING MODEL =====")
    print(f"Configuration: {mode}")

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_ID,
        token=False,
    )

    quantization_config = (
        get_quantization_config(mode)
    )

    kwargs = {
        "dtype": DTYPE,
        "device_map": {"": 0},
        "token": False,
        "low_cpu_mem_usage": True,
    }

    if quantization_config is not None:

        kwargs["quantization_config"] = (
            quantization_config
        )

    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()

    start = time.perf_counter()

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        **kwargs,
    )

    model.eval()

    model.generation_config.do_sample = False
    model.generation_config.temperature = None
    model.generation_config.top_p = None
    model.generation_config.top_k = None

    torch.cuda.synchronize()

    load_time = time.perf_counter() - start

    allocated_mib = (
        torch.cuda.memory_allocated()
        / 1024**2
    )

    reserved_mib = (
        torch.cuda.memory_reserved()
        / 1024**2
    )

    loading_peak_mib = (
        torch.cuda.max_memory_allocated()
        / 1024**2
    )

    footprint_mib = (
        model.get_memory_footprint()
        / 1024**2
    )

    int8_layers = sum(
        isinstance(module, bnb.nn.Linear8bitLt)
        for module in model.modules()
    )

    int4_layers = sum(
        isinstance(module, bnb.nn.Linear4bit)
        for module in model.modules()
    )

    if mode == "int8" and int8_layers == 0:
        raise RuntimeError(
            "No INT8 layers detected."
        )

    if mode in ["nf4", "nf4_double"]:
        if int4_layers == 0:
            raise RuntimeError(
                "No 4-bit layers detected."
            )

    metadata = {
        "model": MODEL_ID,
        "configuration": mode,
        "gpu": torch.cuda.get_device_name(0),
        "torch_version": str(torch.__version__),
        "bnb_version": bnb.__version__,
        "load_time_seconds": load_time,
        "model_allocated_mib": allocated_mib,
        "model_reserved_mib": reserved_mib,
        "loading_peak_mib": loading_peak_mib,
        "model_footprint_mib": footprint_mib,
        "int8_layers": int8_layers,
        "int4_layers": int4_layers,
    }

    print(f"Load time: {load_time:.2f}s")
    print(f"Allocated: {allocated_mib:.2f} MiB")
    print(f"Reserved: {reserved_mib:.2f} MiB")
    print(f"Footprint: {footprint_mib:.2f} MiB")
    print(f"INT8 layers: {int8_layers}")
    print(f"INT4 layers: {int4_layers}")

    return tokenizer, model, metadata


def run_configuration(mode, validation):

    suffix = (
        "validation"
        if validation
        else "full"
    )

    memory_path = RESULTS_DIR / (
        f"quantization_{mode}_{suffix}_memory.csv"
    )

    benchmark_path = RESULTS_DIR / (
        f"quantization_{mode}_{suffix}.csv"
    )

    tokenizer = None
    model = None

    try:

        tokenizer, model, metadata = (
            load_quantized_model(mode)
        )

        pd.DataFrame([metadata]).to_csv(
            memory_path,
            index=False,
        )

        print("\n===== WARM-UP =====")

        warmup_runs = (
            1 if validation else WARMUP_RUNS
        )

        for run in range(warmup_runs):

            benchmark_prompt(
                tokenizer,
                model,
                "Explain machine learning.",
                use_cache=True,
            )

            print(f"Warm-up {run + 1} completed")

        if validation:

            plan = [
                (
                    "knowledge",
                    PROMPTS["knowledge"],
                    1,
                )
            ]

        else:

            plan = [
                (category, prompt, run + 1)
                for category, prompt in PROMPTS.items()
                for run in range(REPETITIONS)
            ]

            random.Random(
                RANDOM_SEED
            ).shuffle(plan)

        records = []

        print("\n===== INFERENCE BENCHMARK =====")

        for experiment_id, (
            category,
            prompt,
            run,
        ) in enumerate(plan, start=1):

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
            result["status"] = "success"

            records.append(result)

            pd.DataFrame(records).to_csv(
                benchmark_path,
                index=False,
            )

            print(
                f"{mode} | "
                f"{experiment_id}/{len(plan)} | "
                f"{category} | "
                f"{result['latency_seconds']:.3f}s | "
                f"{result['tokens_per_second']:.2f} t/s"
            )

        print("\n===== OUTPUT FILES =====")
        print(memory_path)
        print(benchmark_path)

    finally:

        del model
        del tokenizer

        cleanup()


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--mode",
        choices=CONFIGURATIONS,
        required=True,
    )

    parser.add_argument(
        "--validation",
        action="store_true",
    )

    args = parser.parse_args()

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    if not torch.cuda.is_available():

        raise RuntimeError(
            "CUDA is unavailable."
        )

    print("===== QUANTIZATION BENCHMARK =====")
    print("GPU:", torch.cuda.get_device_name(0))
    print("CUDA:", torch.version.cuda)
    print("Mode:", args.mode)
    print("Validation:", args.validation)

    run_configuration(
        args.mode,
        args.validation,
    )

    print("\nBenchmark completed successfully.")


if __name__ == "__main__":
    main()
