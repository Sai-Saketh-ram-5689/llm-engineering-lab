# LLM Engineering Lab

**Practical LLM engineering research on resource-constrained consumer GPUs.**

[![Repository Tests](https://github.com/Sai-Saketh-ram-5689/llm-engineering-lab/actions/workflows/ci.yml/badge.svg)](https://github.com/Sai-Saketh-ram-5689/llm-engineering-lab/actions/workflows/ci.yml)
![Python 3.12](https://img.shields.io/badge/Python-3.12-1E3A8A)
![PyTorch CUDA 12.8](https://img.shields.io/badge/PyTorch-CUDA%2012.8-334155)
![GPU](https://img.shields.io/badge/GPU-RTX%203050%20Laptop%204%20GiB-475569)
[![License: MIT](https://img.shields.io/badge/License-MIT-64748B)](LICENSE)

How much LLM can you run, and how fast, on a 4 GiB laptop GPU? This repository measures it. It holds
benchmark scripts, the raw CSV results of every run, and the code that turns them into charts. The experiments
cover quantization (FP16, INT8, NF4), KV caching, time to first token, context-length scaling, GPU telemetry and
a deterministic quality evaluation of Qwen2.5 0.5B and 1.5B.

Every number below is recomputed from the CSV files in [`results/`](results/). Every chart regenerates from those
files without a GPU.

## Findings at a glance

| Finding | Setup | Evidence |
| --- | --- | --- |
| **NF4 with double quantization cuts model memory by 54.01%** (949.42 → 436.63 MiB) and keeps 71% of FP16 throughput (14.99 vs 21.04 tok/s) | Qwen2.5-0.5B, 12 timed runs per configuration | [quantization](#quantization) |
| **INT8 is the slowest option here**: 36.5% less memory than FP16 but 6.22 tok/s, 3.4× slower | bitsandbytes LLM.int8, same 12 runs | [quantization](#quantization) |
| **The 1.5B model scores 70% vs 46% for 0.5B** on strict accuracy and uses 2.5× the peak memory (1,178 vs 472 MiB) | Both NF4, greedy decoding, 50 custom questions | [quality evaluation](#quality-evaluation) |
| **A 4,096-token prompt fits in 3.10 GiB**; mean time to first token grows from 73 ms at 128 tokens to 3.1 s at 4,096 | Qwen2.5-0.5B FP16, 9 lengths × 3 runs | [context scaling](#context-scaling) |
| **Decoding runs at about 13.7 tok/s** (median inter-token latency 73.5 ms) after a median 89 ms time to first token | Qwen2.5-0.5B FP16, 20 runs, 2,400 timed tokens | [token latency](#token-latency) |
| **Throughput tracks the GPU clock** (Pearson r = 0.916) | 20 FP16 runs matched to `nvidia-smi` samples at about 1 s | [GPU telemetry](#gpu-telemetry) |
| **The KV cache helps only a little at this scale**: +4.8% aggregate throughput, median paired speedup 1.06×, and 4 of 20 runs were slower with the cache | Qwen2.5-0.5B FP16, 20 paired runs, 128 new tokens | [KV cache](#kv-cache) |
| **Neither 4-bit model wins everywhere**: Qwen3-1.7B beats Qwen2.5-1.5B on GSM8K (78.0% vs 68.5%) and loses on ARC-Easy (79.7% vs 87.3%) | Pre-registered comparison, 800 paired questions, Holm-adjusted p < 0.05 for both | [model comparison](#pre-registered-comparison-qwen25-15b-vs-qwen3-17b) |

## What I learned

- **Memory, not compute, decides what runs on 4 GiB.** NF4 fits a model in under half the memory at a modest speed
  cost. That headroom is what makes the 1.5B model, and its 24-point accuracy gain, usable on this card.
- **Quantization is not automatically faster.** bitsandbytes INT8 (LLM.int8) saves memory but, at batch size 1 on
  this card, was the slowest configuration measured: 3.4× slower than FP16 and 2.4× slower than NF4.
- **Prefill cost grows faster than linearly with prompt length.** Time to first token rose about 42× while the prompt
  grew 32×. Peak memory grew by about 2.2 GiB, far more than the model's theoretical KV cache (48 MiB at 4,096
  tokens), so temporary tensors during prefill, not the cache itself, set the memory ceiling at long context.
- **Small, short generations hide the KV cache benefit.** With 128 new tokens on a 0.5B model, per-token overhead
  dominates. In the paired runs the four largest speedups were all fifth repetitions, which points to GPU clock
  state as a confounder. That is why the telemetry experiment exists.
- **Strict scoring measures format as well as knowledge.** A correct answer wrapped in an unrequested explanation
  can be marked wrong. The scorer is deliberately strict, and the limitation is documented rather than tuned away.
- **A pilot can point the wrong way.** In 50 pilot questions Qwen2.5-1.5B led Qwen3-1.7B on BoolQ by 16 points. On 300
  new questions Qwen3 was 5 points ahead, with no significant difference. The GSM8K gap also shrank, from 18 points to 9.5.
  Testing on reserved questions is what caught this.
- **The scorer needs testing as much as the model.** In the benchmark pilot, Qwen3-1.7B in thinking mode first scored
  22% on ARC-Easy because the scorer could not read answers written as `\boxed{B}`. Reading them gives 68%.

## Hardware and software

| Component | Configuration |
| --- | --- |
| GPU | NVIDIA GeForce RTX 3050 Laptop GPU, 4 GiB VRAM |
| OS | Windows |
| Python | 3.12 (managed with `uv`, locked in `uv.lock`) |
| Framework | PyTorch 2.11 with CUDA 12.8, Hugging Face Transformers |
| Quantization | bitsandbytes 0.50 |
| Models | `Qwen/Qwen2.5-0.5B-Instruct`, `Qwen/Qwen2.5-1.5B-Instruct`; the benchmark pilot adds Qwen3-0.6B, Qwen3-1.7B and SmolLM2-360M-Instruct |
| Analysis | pandas, NumPy, Matplotlib |
| Tests | `unittest`, run on every push by GitHub Actions |

## Methodology

- **Prompts.** Four categories (knowledge, technical, coding, reasoning). The benchmarks use greedy decoding
  (`do_sample=False`) and 128 new tokens unless stated.
- **Order and warm-up.** Each benchmark script runs untimed warm-up generations first (2 in the throughput,
  quantization and model-comparison scripts), then shuffles the run plan with a fixed seed so that slow drift such
  as thermal state does not line up with one category or configuration.
- **Repetitions.** Throughput, TTFT and KV cache benchmarks run 5 repetitions per category (20 runs). The quantization
  and model-comparison scripts run 3 repetitions per prompt. Context scaling runs 3 repetitions per length and
  generates 64 tokens.
- **Throughput.** "Aggregate throughput" is total generated tokens divided by total generation time across a set of
  runs, so long runs are not under-weighted.
- **Latency.** Time to first token (TTFT) is measured from the start of generation to the first new token.
  Inter-token latency (ITL) is the gap between consecutive tokens. TPOT is the mean ITL of one run.
- **Memory.** "Model allocation" is the CUDA memory allocated after loading. "Peak allocation" is
  `torch.cuda.max_memory_allocated` during generation.
- **Telemetry.** GPU clock, power, temperature and utilisation were sampled with `nvidia-smi` at about 1 s
  intervals. Samples were matched to runs by timestamp.
- **Quality.** 50 questions, 10 per category (knowledge, AI/ML, Python output prediction, reasoning, instruction
  following). Each question names a deterministic scoring method: normalised exact match, case-sensitive match,
  numeric parsing or multiple-choice extraction. Strict accuracy requires the right answer in the requested format.

## Results

### Quantization

| Configuration | Model allocation | vs FP16 | Aggregate tok/s |
| --- | ---: | ---: | ---: |
| FP16 | 949.42 MiB | — | 21.04 |
| INT8 | 602.58 MiB | −36.5% | 6.22 |
| NF4 | 452.20 MiB | −52.4% | 15.18 |
| NF4 + double quantization | 436.63 MiB | −54.0% | 14.99 |

![Quantization memory](reports/figures/05_quantization_memory.png)
![Quantization trade-off](reports/figures/06_quantization_tradeoff.png)

Analysis: [docs/quantization_analysis.md](docs/quantization_analysis.md)

### Quality evaluation

| Category | Qwen2.5-0.5B | Qwen2.5-1.5B |
| --- | ---: | ---: |
| Knowledge | 50% | 80% |
| AI/ML | 80% | 40% |
| Python output prediction | 10% | 80% |
| Reasoning | 20% | 60% |
| Instruction following | 70% | 90% |
| **Overall strict accuracy** | **46% (23/50)** | **70% (35/50)** |
| Peak memory (NF4) | 472 MiB | 1,178 MiB |

The smaller model wins on AI/ML questions (80% vs 40%). Ten questions per category is too few to read much into a
single category.

> **Interpretation note (added in the audit).** Five of the six Qwen 1.5B AI/ML "failures" are the correct option letter followed by the option text, for example `C. Quantization`. A post-hoc lenient multiple-choice extraction gives Qwen 1.5B 90% on AI/ML and 80% overall. Qwen 0.5B is unchanged at 46%. The AI/ML contrast in this table therefore reflects formatting behaviour more than knowledge. The strict scores above remain the reported results. See [docs/repository_audit.md](docs/repository_audit.md) (finding A6).

![Model quality comparison](reports/figures/07_model_quality_comparison.png)
![Accuracy versus memory](reports/figures/08_accuracy_vs_memory.png)

Analysis: [docs/quality_evaluation_analysis.md](docs/quality_evaluation_analysis.md) ·
[docs/model_comparison_analysis.md](docs/model_comparison_analysis.md)

### Pre-registered comparison: Qwen2.5-1.5B vs Qwen3-1.7B

Which 4-bit model is the better small generalist on this GPU? The question, items, scorer and statistical test were
[committed](docs/protocols/phase3_model_comparison.md) before any of these questions were run. Both models (NF4, greedy
decoding, no thinking mode) answered the same questions, which were kept apart from the pilot below.

| Benchmark | Questions | Qwen2.5-1.5B | Qwen3-1.7B | Difference (95% CI) | Adjusted p | Result |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| GSM8K (maths) | 200 | 68.5% | **78.0%** | +9.5 (+3.0 to +16.0) | 0.019 | Qwen3 higher, as predicted |
| ARC-Easy (science) | 300 | **87.3%** | 79.7% | −7.7 (−12.7 to −2.7) | 0.011 | Qwen2.5 higher |
| BoolQ (yes/no) | 300 | 72.7% | 78.0% | +5.3 (−0.3 to +11.0) | 0.089 | No difference detected; the prediction was Qwen2.5 higher |

Differences are in percentage points, Qwen3 minus Qwen2.5. Tests are exact McNemar with Holm correction over the three benchmarks.

- **The GSM8K result depends on lenient scoring.** When the answer must also be in the requested format, Qwen3 scores 61.5% and
  Qwen2.5 64.5%.
- **Part of the ARC-Easy gap may be format.** Qwen3 hit the 32-token answer limit on 95% of these questions, and 11 of its
  answers could not be read. Had all 11 been right, it would have scored 83.3%, still below Qwen2.5.
- **Qwen2.5 is faster**: a median of 13.4 s against 19.2 s per GSM8K question, and 0.5 s against 2.5 s on ARC-Easy.
- **Deviation.** A bug in the completeness check blocked the automatic analysis. It was fixed during data collection, before any
  analysis, and is [recorded in the protocol](docs/protocols/phase3_model_comparison.md#8-deviations).

The benchmarks are public, so either model may have seen some questions in training. The scores are not comparable to
published leaderboards. Full output: [`analysis.json`](results/confirmatory/phase3_model_comparison/analysis.json).

### Standard benchmarks (exploratory pilot)

Five small models, seven configurations, 50 items each from four public benchmarks, run overnight from 31 December 2026 to
1 January 2027.
This pilot tested the pipeline before the pre-registered comparison above. It is **not** a benchmark claim:
with 50 items the 95% intervals reach about ±14 points, so small gaps mean little.

| Model | Precision | GSM8K (maths) | ARC-Easy (science) | BoolQ (yes/no) | IFEval (instructions) | Peak memory |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| SmolLM2-360M | FP16 | 14% | 28% | 54% | 36% | 784 MiB |
| Qwen2.5-0.5B | FP16 | 44% | 76% | 62% | 30% | 1,014 MiB |
| Qwen3-0.6B | FP16 | 62% | 76% | 58% | 66% | 1,298 MiB |
| Qwen3-0.6B, thinking | FP16 | 66% | 74% | 66% | 72% | 1,456 MiB |
| Qwen2.5-1.5B | NF4 | 60% | **94%** | 72% | 36% | 1,236 MiB |
| Qwen3-1.7B | NF4 | 78% | 90% | 56% | 72% | 1,512 MiB |
| Qwen3-1.7B, thinking | NF4 | **80%** | 68% | **76%** | **74%** | 1,673 MiB |

![Accuracy versus latency in the pilot](results/reports/overnight_20261224/figures/accuracy_vs_latency.png)
![Accuracy versus memory in the pilot](results/reports/overnight_20261224/figures/accuracy_vs_vram.png)

- **Thinking mode is expensive.** Median time per GSM8K question rose from 15 s to 66 s on Qwen3-1.7B, for one more
  correct answer out of 50. BoolQ showed the largest gain (56% to 76%), and ARC-Easy fell from 90% to 68%.
- **Some thinking runs never answered.** Up to 20% of items in a benchmark used up the token budget while still
  thinking. They count as wrong.
- **Scoring.** GSM8K, ARC-Easy and BoolQ use the lenient (normalized) score; IFEval is strict prompt-level accuracy.
  Strict scores are far lower for some models (Qwen2.5-0.5B on GSM8K: 6% strict, 44% lenient).
- **Post-hoc correction.** The `\boxed{}` rule was added after seeing these results. It changed only the two
  thinking-mode ARC-Easy scores (42% to 74% and 22% to 68%). The
  [original records](results/evals/pilot/) are unmodified, and the [corrected summaries](results/evals/pilot_rescored/)
  list every changed item.
- **Decoding differs by mode.** Thinking runs are sampled once with a fixed seed, and all other runs are greedy.

Protocol: [docs/evaluation_protocol.md](docs/evaluation_protocol.md)

### Context scaling

| Prompt length | Mean TTFT | Peak allocation |
| ---: | ---: | ---: |
| 128 tokens | 73 ms | 966 MiB |
| 2,048 tokens | 852 ms | 1,548 MiB |
| 4,096 tokens | 3,105 ms | 3,177 MiB |

4,096 tokens is the longest prompt tested, not the model's context limit.

![Context scaling](reports/figures/04_context_scaling.png)

Analysis: [docs/context_scaling_analysis.md](docs/context_scaling_analysis.md)

### Token latency

![Token latency](reports/figures/09_token_latency.png)

Median TTFT is 89 ms (p95 128 ms) and the median inter-token latency is 73.5 ms across 2,400 tokens.

### GPU telemetry

![GPU clock correlation](reports/figures/02_gpu_clock_correlation.png)

Throughput and the mean graphics clock during each run correlate strongly (r = 0.916, 20 runs). This is an
association, not proof of cause. [`randomized_fp16.csv`](results/randomized_fp16.csv) and the profiled run file are
the same run saved under two names.

Analysis: [docs/gpu_performance_analysis.md](docs/gpu_performance_analysis.md)

### KV cache

![KV cache comparison](reports/figures/03_kv_cache_comparison.png)
![KV cache paired runs](reports/figures/10_kv_cache_paired.png)

Aggregate throughput rose from 16.07 to 16.84 tok/s with the cache. The per-run view is more mixed: median
speedup 1.06×, range 0.72× to 1.86×, and 4 of 20 runs were slower with the cache.

### Sequential vs randomized order

![Inference throughput](reports/figures/01_inference_throughput.png)

## Where the data lives

| Experiment | Script | Raw results | Figure |
| --- | --- | --- | --- |
| Throughput baseline | `src/benchmark.py` | `results/baseline_fp16*.csv`, `results/randomized_fp16*.csv` | 01 |
| GPU telemetry | `src/benchmark.py` + `nvidia-smi` | `results/profiled_fp16_*.csv`, `results/gpu_telemetry_*.csv` | 02 |
| KV cache | `src/kv_cache_benchmark.py` | `results/kv_cache_*.csv` | 03, 10 |
| Context scaling | `src/context_scaling_benchmark.py` | `results/context_scaling_*.csv` | 04 |
| Quantization | `src/quantization_benchmark.py` | `results/quantization_*.csv` | 05, 06 |
| Quality | `evaluation/run_evaluation.py` | `results/quality/*.csv`, `datasets/evaluation_dataset.jsonl` | 07, 08 |
| Token latency | `src/ttft_benchmark.py` | `results/ttft_*.csv`, `results/token_timings.csv` | 09 |
| Pre-registered comparison | `scripts/run_model_comparison.py` | `results/confirmatory/phase3_model_comparison/` | — |
| Benchmark pilot | `src/llmlab/evals/pilot.py` | `results/evals/pilot/`, `results/evals/pilot_rescored/` | accuracy vs latency, vs memory |
| Model comparison | `src/model_comparison.py` | `results/comparison_*.csv` | — |

Files ending in `_summary.csv` hold per-category aggregates. Files ending in `_memory.csv` hold load-time memory.
Files with `_validation` in the name come from short smoke runs (`--validation`), not the reported results.

## Research platform (in progress)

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

### Platform documentation

- [Repository audit](docs/repository_audit.md)
- [Research roadmap](docs/research_roadmap.md)
- [Experimental protocol](docs/experimental_protocol.md)
- [Research questions and hypotheses](docs/research_questions.md)
- [Hardware constraints](docs/hardware_constraints.md)
- [Implementation status](docs/implementation_status.md)

## Reproduce

### Without a GPU: check the analysis

```bash
# CPU-only unit tests. Tests that need a GPU or optional libraries skip themselves.
pip install "numpy>=2" "pyyaml>=6" "psutil>=7"
PYTHONPATH=src python -m unittest discover -s tests -v

# Regenerate all 10 figures from the committed CSVs
uv run --no-project --with pandas --with matplotlib python reports/generate_figures.py
```

### With an NVIDIA GPU: rerun the experiments

```bash
uv sync --locked                       # installs PyTorch for CUDA 12.8 from the PyTorch index

uv run python src/model_inspector.py   # parameter count and memory footprint
uv run python src/benchmark.py         # throughput baseline
uv run python src/kv_cache_benchmark.py
uv run python src/ttft_benchmark.py
uv run python src/context_scaling_benchmark.py

uv run python src/quantization_benchmark.py --mode nf4 --validation   # quick check
uv run python src/quantization_benchmark.py --mode nf4                # full run; modes: fp16, int8, nf4, nf4_double

uv run hf download Qwen/Qwen2.5-1.5B-Instruct
uv run python src/model_comparison.py --model 1.5b --mode nf4

uv run python evaluation/build_dataset.py
uv run python evaluation/run_evaluation.py --model 0.5b --mode nf4
uv run python evaluation/run_evaluation.py --model 1.5b --mode nf4

uv run python reports/generate_figures.py
```

### GPU telemetry with `run_profiled_benchmark.ps1`

The PowerShell wrapper runs one benchmark while `nvidia-smi` samples temperature, utilisation, memory, power and
clocks (the same columns as the committed telemetry). It writes `results/gpu_telemetry_<timestamp>.csv`, prints peak
memory, power and temperature, and for the baseline benchmark also saves
`results/profiled_fp16_<timestamp>.csv` and `results/profiled_fp16_summary_<timestamp>.csv`, the files used by the
[GPU telemetry](#gpu-telemetry) analysis.

```powershell
.\run_profiled_benchmark.ps1                                    # baseline: src/benchmark.py
.\run_profiled_benchmark.ps1 -Benchmark ttft                    # also kv_cache, context, quantization, comparison, evaluation
.\run_profiled_benchmark.ps1 -Benchmark quantization -BenchmarkArgs '--mode','nf4','--validation'
.\run_profiled_benchmark.ps1 -SampleIntervalMs 500 -Python .venv\Scripts\python.exe
```

Requirements:

- Windows PowerShell 5.1 or PowerShell 7. If scripts are blocked, run
  `powershell -ExecutionPolicy Bypass -File .\run_profiled_benchmark.ps1`.
- An NVIDIA GPU and driver that provide `nvidia-smi`, and CUDA-enabled PyTorch (`uv sync --locked` installs the
  CUDA 12.8 build).
- `uv`, unless you pass `-Python`.
- VRAM: the FP16 baseline with Qwen2.5-0.5B peaked at about 1.1 GiB of GPU memory in a test run on the RTX 3050
  (4 GiB). The committed 1.5B runs all use 8-bit or 4-bit quantization.

On Linux or macOS, run the benchmark and sample the GPU in a second terminal instead:

```bash
nvidia-smi --query-gpu=timestamp,temperature.gpu,utilization.gpu,memory.used,power.draw,clocks.gr,clocks.mem --format=csv -l 1 > results/gpu_telemetry.csv
```

## Repository structure

```text
llm-engineering-lab/
├── configs/        pinned model and dataset registries, YAML experiment definitions
├── src/            benchmark scripts (inference, throughput, KV cache, TTFT, context, quantization, comparison)
│   └── llmlab/     research framework (registry, loader, telemetry, statistics, tracking, evaluation, CLI)
├── scripts/        overnight driver, test runner and verification tools
├── evaluation/     dataset builder, deterministic scorers, evaluation runner
├── datasets/       50-question evaluation set (JSONL)
├── results/        raw CSV results, append-only framework runs, evaluation records, historical checksums
├── reports/        figure generation script and the 10 figures
├── docs/           written analysis per experiment, protocols, audits
├── tests/          unit tests for the scorers, framework, protocols and data integrity
├── run_profiled_benchmark.ps1   runs a benchmark with nvidia-smi GPU telemetry (Windows)
└── .github/        CI: syntax check and unit tests on every push
```

## Limitations

- One consumer GPU on Windows. Clock and power behaviour vary between laptops, so treat absolute numbers as
  specific to this machine.
- Small samples: 12 timed runs per quantization configuration, 20 per latency benchmark, 3 per context length, and
  10 questions per quality category.
- Batch size 1 and short generations (64–128 tokens) only. Serving workloads with batching behave differently.
- Telemetry was sampled at about 1 s, which is coarse next to runs of 3–18 s.
- Strict scoring can reject correct answers that include extra explanation. Validation-mode questions overlap with
  the full dataset.
- Python output prediction does not measure general code generation.
- `results/randomized_fp16.csv` is byte-identical to the profiled session file, so the original randomized run was
  overwritten (audit finding A1). Figure 1 therefore compares the sequential baseline with the profiled session.
- Historical runs did not record AC power state, Windows power mode or model revisions.

## Roadmap

- LoRA and QLoRA fine-tuning within the same 4 GiB budget
- Comparing serving engines (llama.cpp, vLLM where it fits) on identical prompts
- A confirmatory test of thinking mode, on the items still held in reserve
- Batch-size and generation-length sweeps for the KV cache study

## License

MIT. See [LICENSE](LICENSE). Model weights are downloaded from Hugging Face under their own licenses.
