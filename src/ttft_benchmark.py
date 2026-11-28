
import random
import time

import pandas as pd
import torch

from transformers.generation.streamers import BaseStreamer

from inference import load_model, DEVICE, MODEL_ID

from benchmark import (
    PROMPTS,
    RESULTS_DIR,
    REPETITIONS,
    RANDOM_SEED,
    MAX_NEW_TOKENS,
)


class TimingStreamer(BaseStreamer):

    def __init__(self):
        self.timestamps = []
        self.skip_prompt = True

    def put(self, value):

        # The first call contains the input prompt.
        if self.skip_prompt:
            self.skip_prompt = False
            return

        self.timestamps.append(time.perf_counter())

    def end(self):
        pass


@torch.inference_mode()
def measure_ttft(tokenizer, model, prompt):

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

    streamer = TimingStreamer()

    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()

    start = time.perf_counter()

    outputs = model.generate(
        **inputs,
        max_new_tokens=MAX_NEW_TOKENS,
        do_sample=False,
        use_cache=True,
        streamer=streamer,
    )

    torch.cuda.synchronize()

    end = time.perf_counter()

    timestamps = streamer.timestamps

    generated = outputs[0, input_tokens:]

    output_tokens = generated.numel()

    if len(timestamps) != output_tokens:
        raise RuntimeError(
            "Token timestamp count mismatch."
        )

    latency = end - start

    ttft = timestamps[0] - start

    intervals = [
        current - previous
        for previous, current in zip(
            timestamps[:-1],
            timestamps[1:],
        )
    ]

    if output_tokens > 1:

        decode_time = (
            timestamps[-1] - timestamps[0]
        )

        tpot = decode_time / (output_tokens - 1)

        decode_throughput = (
            (output_tokens - 1) / decode_time
        )

    else:
        tpot = None
        decode_throughput = None

    result = {
        "model": MODEL_ID,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "ttft_ms": ttft * 1000,
        "tpot_ms": (
            tpot * 1000 if tpot is not None else None
        ),
        "latency_seconds": latency,
        "tokens_per_second": output_tokens / latency,
        "decode_throughput": decode_throughput,
        "peak_allocated_gib": (
            torch.cuda.max_memory_allocated()
            / 1024**3
        ),
        "response": tokenizer.decode(
            generated,
            skip_special_tokens=True,
        ),
    }

    token_records = [
        {
            "token_index": index,
            "itl_ms": interval * 1000,
        }
        for index, interval in enumerate(
            intervals,
            start=2,
        )
    ]

    return result, token_records


def main():

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("===== TTFT BENCHMARK =====")

    tokenizer, model = load_model()

    print("\n===== WARM-UP =====")

    for run in range(2):

        measure_ttft(
            tokenizer,
            model,
            "Explain machine learning.",
        )

        print(f"Warm-up {run + 1} completed")

    plan = [
        (category, prompt, run + 1)
        for category, prompt in PROMPTS.items()
        for run in range(REPETITIONS)
    ]

    random.Random(RANDOM_SEED).shuffle(plan)

    records = []
    token_records = []

    for experiment_id, (
        category,
        prompt,
        run,
    ) in enumerate(plan, start=1):

        result, timings = measure_ttft(
            tokenizer,
            model,
            prompt,
        )

        result["experiment_id"] = experiment_id
        result["category"] = category
        result["run"] = run

        records.append(result)

        for timing in timings:

            timing["experiment_id"] = experiment_id
            timing["category"] = category

            token_records.append(timing)

        print(
            f"Experiment {experiment_id:02d}/{len(plan)} | "
            f"{category} | "
            f"TTFT={result['ttft_ms']:.2f} ms | "
            f"TPOT={result['tpot_ms']:.2f} ms | "
            f"Decode={result['decode_throughput']:.2f} t/s"
        )

    df = pd.DataFrame(records)

    df.to_csv(
        RESULTS_DIR / "ttft_benchmark.csv",
        index=False,
    )

    tokens_df = pd.DataFrame(token_records)

    tokens_df.to_csv(
        RESULTS_DIR / "token_timings.csv",
        index=False,
    )

    summary = df.groupby("category").agg(
        experiments=("ttft_ms", "count"),
        mean_ttft_ms=("ttft_ms", "mean"),
        median_ttft_ms=("ttft_ms", "median"),
        p95_ttft_ms=(
            "ttft_ms",
            lambda x: x.quantile(0.95),
        ),
        mean_tpot_ms=("tpot_ms", "mean"),
        mean_decode_throughput=(
            "decode_throughput",
            "mean",
        ),
        mean_latency=("latency_seconds", "mean"),
    )

    summary.to_csv(
        RESULTS_DIR / "ttft_summary.csv"
    )

    print("\n===== TTFT SUMMARY =====")
    print(summary.round(3).to_string())

    print("\n===== INTER-TOKEN LATENCY =====")

    for percentile in [0.50, 0.95, 0.99]:

        value = tokens_df["itl_ms"].quantile(
            percentile
        )

        print(
            f"P{int(percentile * 100)}: "
            f"{value:.2f} ms"
        )

    print("\nTTFT benchmark completed successfully.")


if __name__ == "__main__":
    main()
