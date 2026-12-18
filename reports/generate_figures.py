
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
import numpy as np


ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
FIGURES = ROOT / "reports" / "figures"

FIGURES.mkdir(parents=True, exist_ok=True)

plt.style.use("seaborn-v0_8-whitegrid")

plt.rcParams.update({
    "figure.figsize": (10, 6),
    "figure.dpi": 120,
    "savefig.dpi": 200,
    "font.size": 11,
    "axes.titlesize": 15,
    "axes.labelsize": 11,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

BLUE = "#2563eb"
TEAL = "#0d9488"
GRAY = "#64748b"
ORANGE = "#ea580c"

generated = []


def read_csv(filename):

    path = RESULTS / filename

    if not path.exists():
        raise FileNotFoundError(path)

    return pd.read_csv(path)


def save(fig, filename):

    path = FIGURES / filename

    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)

    generated.append(path)

    print(f"Created: {path.name}")


def aggregate_throughput(df):

    return (
        df["output_tokens"].sum()
        / df["latency_seconds"].sum()
    )


# ==========================================
# FIGURE 1: INFERENCE THROUGHPUT
# ==========================================

def plot_inference_throughput():

    baseline = read_csv("baseline_fp16.csv")
    randomized = read_csv("randomized_fp16.csv")

    categories = [
        "knowledge",
        "technical",
        "coding",
        "reasoning",
    ]

    baseline_mean = (
        baseline.groupby("category")
        ["tokens_per_second"]
        .mean()
        .reindex(categories)
    )

    randomized_mean = (
        randomized.groupby("category")
        ["tokens_per_second"]
        .mean()
        .reindex(categories)
    )

    x = np.arange(len(categories))

    fig, ax = plt.subplots()

    ax.bar(
        x - 0.18,
        baseline_mean,
        width=0.36,
        color=GRAY,
        label="Sequential",
    )

    ax.bar(
        x + 0.18,
        randomized_mean,
        width=0.36,
        color=TEAL,
        label="Randomized",
    )

    ax.set_xticks(x, categories)
    ax.set_ylabel("Mean tokens per second")
    ax.set_title("Sequential vs Randomized Inference")
    ax.legend()

    save(fig, "01_inference_throughput.png")


# ==========================================
# FIGURE 2: GPU CLOCK CORRELATION
# ==========================================

def plot_gpu_correlation():

    benchmark = read_csv(
        "profiled_fp16_20261127_142235.csv"
    )

    telemetry = read_csv(
        "gpu_telemetry_20261127_142235.csv"
    )

    telemetry.columns = telemetry.columns.str.strip()

    clock_col = next(
        col for col in telemetry.columns
        if col.startswith("clocks.current.graphics")
    )

    telemetry["clock_mhz"] = pd.to_numeric(
        telemetry[clock_col]
        .astype(str)
        .str.extract(r"([\d.]+)")[0],
        errors="coerce",
    )

    telemetry["timestamp"] = pd.to_datetime(
        telemetry["timestamp"],
        errors="coerce",
    )

    benchmark["start"] = (
        pd.to_datetime(
            benchmark["started_at"],
            utc=True,
        )
        .dt.tz_convert("Asia/Kolkata")
        .dt.tz_localize(None)
    )

    benchmark["end"] = (
        pd.to_datetime(
            benchmark["ended_at"],
            utc=True,
        )
        .dt.tz_convert("Asia/Kolkata")
        .dt.tz_localize(None)
    )

    rows = []

    for _, row in benchmark.iterrows():

        samples = telemetry[
            (telemetry["timestamp"] >= row["start"])
            & (telemetry["timestamp"] <= row["end"])
        ]

        if not samples.empty:

            rows.append({
                "clock_mhz": samples["clock_mhz"].mean(),
                "throughput": row["tokens_per_second"],
            })

    matched = pd.DataFrame(rows).dropna()

    if len(matched) < 2:
        raise ValueError("Insufficient matched telemetry")

    correlation = matched[
        ["clock_mhz", "throughput"]
    ].corr().iloc[0, 1]

    fig, ax = plt.subplots()

    ax.scatter(
        matched["clock_mhz"],
        matched["throughput"],
        color=TEAL,
        s=65,
        alpha=0.8,
    )

    ax.set_xlabel("Mean GPU graphics clock (MHz)")
    ax.set_ylabel("Tokens per second")
    ax.set_title(
        f"GPU Clock vs Throughput (r = {correlation:.3f})"
    )

    save(fig, "02_gpu_clock_correlation.png")


# ==========================================
# FIGURE 3: KV CACHE
# ==========================================

def plot_kv_cache():

    df = read_csv("kv_cache_benchmark.csv")

    cache = (
        df["use_cache"]
        .astype(str)
        .str.lower()
        .map({"true": True, "false": False})
    )

    values = [
        aggregate_throughput(df[cache == False]),
        aggregate_throughput(df[cache == True]),
    ]

    fig, ax = plt.subplots()

    bars = ax.bar(
        ["Cache disabled", "Cache enabled"],
        values,
        color=[GRAY, TEAL],
        width=0.55,
    )

    ax.bar_label(bars, fmt="%.2f", padding=4)
    ax.set_ylim(0, max(values) * 1.2)
    ax.set_ylabel("Aggregate tokens per second")
    ax.set_title("KV Cache Performance Comparison")

    save(fig, "03_kv_cache_comparison.png")


# ==========================================
# FIGURE 4: CONTEXT SCALING
# ==========================================

def plot_context_scaling():

    df = read_csv("context_scaling_full.csv")

    df = df[df["status"] == "success"].copy()

    def find_column(candidates):

        for col in candidates:

            if col in df.columns:
                return col

        raise KeyError(
            f"Expected one of {candidates}. "
            f"Available: {list(df.columns)}"
        )

    context_col = find_column([
        "context_length",
        "context_tokens",
        "input_tokens",
    ])

    ttft_col = find_column([
        "ttft_ms",
        "time_to_first_token_ms",
    ])

    memory_col = find_column([
        "peak_allocated_mib",
        "peak_vram_mib",
    ])

    summary = (
        df.groupby(context_col)[
            [ttft_col, memory_col]
        ]
        .mean()
        .sort_index()
    )

    fig, ax = plt.subplots()

    ax.plot(
        summary.index,
        summary[ttft_col],
        color=BLUE,
        marker="o",
        label="TTFT",
    )

    ax.set_xlabel("Input context length (tokens)")
    ax.set_ylabel("TTFT (ms)", color=BLUE)

    ax2 = ax.twinx()

    ax2.plot(
        summary.index,
        summary[memory_col],
        color=ORANGE,
        marker="s",
        label="Peak allocation",
    )

    ax2.set_ylabel(
        "Peak GPU allocation (MiB)",
        color=ORANGE,
    )

    ax.set_title("Context Length, Latency and GPU Memory")

    ax.legend(loc="upper left")
    ax2.legend(loc="upper right")

    save(fig, "04_context_scaling.png")


# ==========================================
# QUANTIZATION DATA
# ==========================================

def get_quantization_data():

    rows = []

    for mode in [
        "fp16",
        "int8",
        "nf4",
        "nf4_double",
    ]:

        raw = read_csv(
            f"quantization_{mode}_full.csv"
        )

        memory = read_csv(
            f"quantization_{mode}_full_memory.csv"
        )

        rows.append({
            "mode": mode,
            "memory_mib": memory[
                "model_allocated_mib"
            ].iloc[0],
            "throughput": aggregate_throughput(raw),
        })

    return pd.DataFrame(rows)


# ==========================================
# FIGURE 5: QUANTIZATION MEMORY
# ==========================================

def plot_quantization_memory():

    df = get_quantization_data()

    fig, ax = plt.subplots()

    bars = ax.bar(
        ["FP16", "INT8", "NF4", "NF4 + DQ"],
        df["memory_mib"],
        color=[GRAY, BLUE, TEAL, ORANGE],
    )

    ax.bar_label(bars, fmt="%.1f", padding=4)

    ax.set_ylim(0, df["memory_mib"].max() * 1.2)
    ax.set_ylabel("Model allocation (MiB)")
    ax.set_title("GPU Memory Savings from Quantization")

    save(fig, "05_quantization_memory.png")


# ==========================================
# FIGURE 6: QUANTIZATION TRADE-OFF
# ==========================================

def plot_quantization_tradeoff():

    df = get_quantization_data()

    fig, ax = plt.subplots()

    for _, row in df.iterrows():

        ax.scatter(
            row["memory_mib"],
            row["throughput"],
            s=100,
            color=TEAL,
        )

        ax.annotate(
            row["mode"].upper(),
            (
                row["memory_mib"],
                row["throughput"],
            ),
            xytext=(8, 6),
            textcoords="offset points",
        )

    ax.margins(0.18)

    ax.set_xlabel("Model allocation (MiB)")
    ax.set_ylabel("Aggregate tokens per second")
    ax.set_title("Quantization: Memory vs Throughput")

    save(fig, "06_quantization_tradeoff.png")


# ==========================================
# QUALITY DATA
# ==========================================

def get_quality_data():

    models = {}

    for model in ["0.5b", "1.5b"]:

        models[model] = read_csv(
            f"quality/quality_{model}_nf4_full.csv"
        )

    return models


# ==========================================
# FIGURE 7: CATEGORY ACCURACY
# ==========================================

def plot_quality_comparison():

    models = get_quality_data()

    categories = [
        "knowledge",
        "ai_ml",
        "python",
        "reasoning",
        "instruction",
    ]

    small = (
        models["0.5b"]
        .groupby("category")["score"]
        .mean()
        .reindex(categories) * 100
    )

    large = (
        models["1.5b"]
        .groupby("category")["score"]
        .mean()
        .reindex(categories) * 100
    )

    x = np.arange(len(categories))

    fig, ax = plt.subplots()

    bars1 = ax.bar(
        x - 0.18,
        small,
        width=0.36,
        color=GRAY,
        label="Qwen 0.5B",
    )

    bars2 = ax.bar(
        x + 0.18,
        large,
        width=0.36,
        color=TEAL,
        label="Qwen 1.5B",
    )

    ax.bar_label(bars1, fmt="%.0f%%", padding=3)
    ax.bar_label(bars2, fmt="%.0f%%", padding=3)

    ax.set_xticks(x, categories)
    ax.set_ylim(0, 115)
    ax.set_ylabel("Strict accuracy (%)")
    ax.set_title("Model Quality Across Five Categories")
    ax.legend()

    save(fig, "07_model_quality_comparison.png")


# ==========================================
# FIGURE 8: ACCURACY VS MEMORY
# ==========================================

def plot_accuracy_memory():

    models = get_quality_data()

    fig, ax = plt.subplots()

    for model, df in models.items():

        memory = read_csv(
            f"quality/quality_{model}_nf4_full_memory.csv"
        )

        allocation = memory[
            "model_allocated_mib"
        ].iloc[0]

        accuracy = df["score"].mean() * 100

        ax.scatter(
            allocation,
            accuracy,
            s=160,
            color=TEAL,
        )

        ax.annotate(
            f"Qwen {model.upper()} NF4",
            (allocation, accuracy),
            xytext=(8, 8),
            textcoords="offset points",
        )

    ax.set_xlim(0, 1700)
    ax.set_ylim(0, 100)

    ax.set_xlabel("Model allocation (MiB)")
    ax.set_ylabel("Strict accuracy (%)")
    ax.set_title("Model Quality vs GPU Memory")

    save(fig, "08_accuracy_vs_memory.png")


# ==========================================
# FIGURE 9: TOKEN LATENCY
# ==========================================

def plot_token_latency():

    ttft = read_csv("ttft_benchmark.csv")
    timings = read_csv("token_timings.csv")

    categories = [
        "knowledge",
        "technical",
        "coding",
        "reasoning",
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    ax1.boxplot(
        [ttft.loc[ttft["category"] == c, "ttft_ms"] for c in categories],
        tick_labels=categories,
        patch_artist=True,
        boxprops={"facecolor": "#dbeafe", "edgecolor": BLUE},
        medianprops={"color": BLUE, "linewidth": 2},
    )

    ax1.set_ylabel("Time to first token (ms)")
    ax1.set_title("Time to First Token by Category")

    itl = timings["itl_ms"]

    ax2.hist(
        itl,
        bins=40,
        color=TEAL,
        alpha=0.85,
    )

    ax2.axvline(
        itl.median(),
        color=GRAY,
        linestyle="--",
        label=f"Median {itl.median():.1f} ms",
    )

    ax2.set_xlabel("Inter-token latency (ms)")
    ax2.set_ylabel("Tokens")
    ax2.set_title("Inter-Token Latency Distribution")
    ax2.legend()

    save(fig, "09_token_latency.png")


# ==========================================
# FIGURE 10: KV CACHE PAIRED RUNS
# ==========================================

def plot_kv_cache_paired():

    df = read_csv("kv_cache_paired.csv").sort_values("latency_speedup")

    colors = [
        TEAL if speedup >= 1 else ORANGE
        for speedup in df["latency_speedup"]
    ]

    labels = [
        f"{category} #{run}"
        for category, run in zip(df["category"], df["run"])
    ]

    fig, ax = plt.subplots(figsize=(10, 7))

    ax.barh(labels, df["latency_speedup"], color=colors)
    ax.axvline(1.0, color=GRAY, linestyle="--", linewidth=1)

    ax.set_xlabel("Latency speedup with KV cache (no-cache time / cache time)")
    ax.set_title(
        f"KV Cache: Paired Runs (median speedup {df['latency_speedup'].median():.2f}x)"
    )

    save(fig, "10_kv_cache_paired.png")


# ==========================================
# MAIN
# ==========================================

def main():

    print("===== RESEARCH FIGURE GENERATION =====")

    functions = [
        plot_inference_throughput,
        plot_gpu_correlation,
        plot_kv_cache,
        plot_context_scaling,
        plot_quantization_memory,
        plot_quantization_tradeoff,
        plot_quality_comparison,
        plot_accuracy_memory,
        plot_token_latency,
        plot_kv_cache_paired,
    ]

    failures = []

    for function in functions:

        try:
            function()

        except Exception as error:

            failures.append(function.__name__)

            print(
                f"FAILED: {function.__name__}: {error}"
            )

    print("\n===== GENERATION SUMMARY =====")
    print(f"Figures generated: {len(generated)}/{len(functions)}")
    print(f"Failed figures: {len(failures)}")
    print(f"Output directory: {FIGURES}")

    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
