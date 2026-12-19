# LLM Engineering Lab

**Reproducible LLM inference benchmarking, GPU profiling, quantization and model evaluation on consumer hardware.**

![Python](https://img.shields.io/badge/Python-3.12-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-CUDA-orange)
![Tests](https://img.shields.io/badge/Unit%20Tests-91%20Passed-brightgreen)
![GPU](https://img.shields.io/badge/GPU-RTX%203050-76B900)

## Overview

LLM Engineering Lab is an experimental AI engineering project investigating the performance, memory efficiency and response quality of small language models on resource-constrained consumer GPUs.

The project implements reproducible benchmarking pipelines, GPU telemetry collection, inference optimization, model quantization and deterministic quality evaluation.

All GPU experiments were conducted locally on an NVIDIA RTX 3050 Laptop GPU with 4 GiB VRAM.

## Key Results

| Experiment | Result |
|---|---|
| NF4 double quantization | 54.01% reduction in model allocation |
| GPU clock and throughput | Pearson correlation of 0.916 |
| KV cache optimization | 4.8% higher aggregate throughput (not statistically established; see [audit A5](docs/repository_audit.md#33-statistical-validity)) |
| Context scaling | Successfully evaluated 4,096 input tokens |
| Model quality | Strict accuracy improved from 46% to 70% (exact McNemar p = 0.023, post hoc) |
| Automated quality evaluation | 100 measured inference runs |
| Software testing | 91 passing unit tests (CPU-only CI) + opt-in GPU integration test |

All claims above were recomputed from the raw CSVs during the [repository audit](docs/repository_audit.md). Historical result files are protected by [checksums](results/HISTORICAL_CHECKSUMS.sha256).

## Research Platform (in progress)

The repository is being extended into a reproducible, hardware-aware evaluation platform (`src/llmlab`). Status by phase, with implemented, tested and executed kept separate, is in [docs/implementation_status.md](docs/implementation_status.md). Live progress is in [RESEARCH_PROGRESS.md](RESEARCH_PROGRESS.md).

| Component | What it provides |
|---|---|
| Model registry ([configs/models.yaml](configs/models.yaml)) | 19 Hub-verified models with pinned commit SHAs, licenses and architecture fields |
| Loader | FP32/FP16/BF16, INT8/NF4/NF4-DQ, GPU/CPU/offload, offline loading at the pinned revision |
| Memory estimator | Weight memory model validated against historical allocations (≤ 1.1% error in 6 of 7 configurations) |
| Performance runner | TTFT, TPOT, raw ITL, prefill/decode/E2E throughput, peak VRAM, 100 ms NVML telemetry (clocks, power, clock-event reasons), GPU energy per token, cold/warm separation, capacity mode |
| Tracking | Append-only run directories, immutable manifests (hardware, software, git commit), resume, automatic validation |
| Statistics | Sample-size-gated percentiles, t and bootstrap CIs, McNemar, paired permutation tests, Holm correction |

```bash
uv sync
uv run llmlab env                      # hardware / software / git snapshot
uv run llmlab models list              # registry, cache state, weight estimates
uv run llmlab models check qwen3-4b --quantization nf4 --context 4096
uv run llmlab perf run --config configs/experiments/perf_validation.yaml
uv run llmlab summarize results/runs/<run_id>
uv run llmlab history verify           # historical evidence integrity
```

## Research Areas

- Local LLM inference with Hugging Face Transformers
- Randomized and repeated inference benchmarking
- GPU telemetry and hardware performance analysis
- KV cache optimization
- Time to first token and inter-token latency
- Context length and GPU memory scaling
- FP16, INT8, NF4 and double quantization
- Multi-model performance comparison
- Deterministic model quality evaluation

## Experimental Environment

| Component | Configuration |
|---|---|
| GPU | NVIDIA GeForce RTX 3050 Laptop GPU |
| VRAM | 4 GiB |
| Operating system | Windows |
| Python | 3.12 |
| Framework | PyTorch with CUDA 12.8 |
| Inference | Hugging Face Transformers |
| Quantization | bitsandbytes |
| Dependency management | uv |
| Data analysis | pandas and NumPy |
| Visualization | Matplotlib |
| Testing | unittest |

## Models

- Qwen/Qwen2.5-0.5B-Instruct
- Qwen/Qwen2.5-1.5B-Instruct

## Experimental Results

### GPU Performance Profiling

GPU telemetry was synchronized with inference experiment timestamps to investigate performance variability.

![GPU clock correlation](reports/figures/02_gpu_clock_correlation.png)

GPU graphics clock and inference throughput exhibited a strong positive correlation. The experiment identifies an association rather than establishing causation.

### KV Cache Optimization

![KV cache comparison](reports/figures/03_kv_cache_comparison.png)

Aggregate throughput increased from 16.07 to 16.84 tokens per second when KV caching was enabled in the tested workload.

### Context Scaling

![Context scaling](reports/figures/04_context_scaling.png)

Increasing input context length resulted in higher time to first token and peak GPU memory allocation.

The maximum successfully tested input length was 4,096 tokens. This is not a determination of the model's maximum supported context length.

### Quantization

![Quantization memory](reports/figures/05_quantization_memory.png)

| Configuration | Model allocation | Aggregate tokens/s |
|---|---:|---:|
| FP16 | 949.42 MiB | 21.04 |
| INT8 | 602.58 MiB | 6.22 |
| NF4 | 452.20 MiB | 15.18 |
| NF4 + Double Quantization | 436.63 MiB | 14.99 |

NF4 provided a favorable memory-throughput trade-off for the tested 0.5B model.

![Quantization trade-off](reports/figures/06_quantization_tradeoff.png)

### Model Quality Evaluation

A custom 50-question evaluation dataset was developed across five categories:

- Factual knowledge
- AI and machine learning concepts
- Python code-output prediction
- Mathematical reasoning
- Instruction following

Both models were evaluated using greedy decoding, NF4 quantization and deterministic scoring.

![Model quality comparison](reports/figures/07_model_quality_comparison.png)

| Category | Qwen 0.5B | Qwen 1.5B |
|---|---:|---:|
| Knowledge | 50% | 80% |
| AI/ML | 80% | 40% |
| Python | 10% | 80% |
| Reasoning | 20% | 60% |
| Instruction following | 70% | 90% |
| **Overall strict accuracy** | **46%** | **70%** |

Strict accuracy measures both correctness and answer-format compliance. Correct answers accompanied by unexpected explanations may be rejected by the scoring engine.

> **Interpretation note (added in the audit).** Five of the six Qwen 1.5B AI/ML "failures" are the correct option letter followed by the option text, for example `C. Quantization`. A post-hoc lenient multiple-choice extraction gives Qwen 1.5B 90% on AI/ML and 80% overall. Qwen 0.5B is unchanged at 46%. The AI/ML contrast in this table therefore reflects formatting behaviour more than knowledge. The strict scores above remain the reported results. See [docs/repository_audit.md](docs/repository_audit.md) (finding A6).

![Accuracy versus memory](reports/figures/08_accuracy_vs_memory.png)

## Repository Structure

```text
llm-engineering-lab/
├── .github/workflows/
├── configs/
│   ├── models.yaml              # pinned, Hub-verified model registry
│   └── experiments/             # YAML experiment definitions
├── src/
│   ├── llmlab/                  # research framework (registry, loader, telemetry, stats, tracking, CLI)
│   ├── inference.py
│   ├── model_inspector.py
│   ├── benchmark.py
│   ├── kv_cache_benchmark.py
│   ├── ttft_benchmark.py
│   ├── context_scaling_benchmark.py
│   ├── quantization_benchmark.py
│   └── model_comparison.py
├── evaluation/
│   ├── build_dataset.py
│   ├── scorer.py
│   └── run_evaluation.py
├── datasets/
├── results/
│   ├── runs/                    # append-only framework runs (manifest, trials.jsonl, telemetry)
│   └── HISTORICAL_CHECKSUMS.sha256
├── reports/
│   ├── generate_figures.py
│   └── figures/
├── docs/
├── tests/
├── run_profiled_benchmark.ps1
├── pyproject.toml
├── uv.lock
└── README.md
```

## Getting Started

### Prerequisites

- Python 3.12
- uv package manager
- Compatible NVIDIA GPU and driver for GPU experiments
- Internet access for initial model downloads

### Install Dependencies

```bash
uv sync --locked
```

### Inspect Model Architecture

```bash
uv run python src/model_inspector.py
```

### Run Interactive Inference

```bash
uv run python src/inference.py
```

### Run Inference Benchmark

```bash
uv run python src/benchmark.py
```

### Run KV Cache Benchmark

```bash
uv run python src/kv_cache_benchmark.py
```

### Measure Token Latency

```bash
uv run python src/ttft_benchmark.py
```

### Run Quantization Benchmark

```bash
uv run python src/quantization_benchmark.py --mode nf4 --validation
```

### Compare Models

Download the larger model before running the comparison:

```bash
uv run hf download Qwen/Qwen2.5-1.5B-Instruct
```

```bash
uv run python src/model_comparison.py --model 1.5b --mode nf4 --validation
```

### Run Quality Evaluation

```bash
uv run python evaluation/build_dataset.py
uv run python evaluation/run_evaluation.py --model 0.5b --mode nf4
uv run python evaluation/run_evaluation.py --model 1.5b --mode nf4
```

### Generate Research Figures

```bash
uv run python reports/generate_figures.py
```

Existing experimental CSV files allow figure generation without running GPU inference again.

### Run Unit Tests

```bash
uv run python -m unittest discover -s tests -v
```

The test suite validates dataset integrity, answer normalization, numerical scoring, multiple-choice scoring and instruction-format compliance.

## Research Documentation

- [GPU performance analysis](docs/gpu_performance_analysis.md)
- [Context scaling analysis](docs/context_scaling_analysis.md)
- [Quantization analysis](docs/quantization_analysis.md)
- [Model comparison analysis](docs/model_comparison_analysis.md)
- [Quality evaluation analysis](docs/quality_evaluation_analysis.md)

Research platform documentation:

- [Repository audit](docs/repository_audit.md)
- [Research roadmap](docs/research_roadmap.md)
- [Experimental protocol](docs/experimental_protocol.md)
- [Research questions and hypotheses](docs/research_questions.md)
- [Hardware constraints](docs/hardware_constraints.md)
- [Implementation status](docs/implementation_status.md)

## Limitations

- Experiments were conducted on a single consumer GPU.
- GPU clock and power variability can affect performance comparisons.
- The quality evaluation dataset contains only 50 custom questions.
- Strict scoring may reject semantically correct answers.
- Validation questions overlap with the full evaluation dataset.
- `results/randomized_fp16.csv` is byte-identical to the profiled session file, so the original randomized run was overwritten (audit finding A1). Figure 1 therefore compares the sequential baseline with the profiled session.
- Historical runs did not record AC power state, Windows power mode or model revisions.
- Python output prediction does not establish general code-generation capability.
- Results are workload-specific and should not be generalized to all hardware or language models.

## Future Work

- Parameter-efficient fine-tuning with LoRA and QLoRA
- Supervised fine-tuning and preference optimization
- Standardized LLM evaluation benchmarks
- Advanced retrieval-augmented generation
- Agentic AI and Model Context Protocol
- Production model serving and observability

## Author

Sai Saketh Ram

AI Engineering Portfolio — 2026

## Acknowledgements

This project uses open-source models and tools from the Qwen, PyTorch, Hugging Face, bitsandbytes and Python communities.
