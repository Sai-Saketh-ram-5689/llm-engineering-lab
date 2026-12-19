# Research Progress

Tracker for the LLM Engineering Lab research platform. Every result listed here points to raw files. *Exploratory* results are hypothesis-generating only. Nothing below is a confirmatory finding yet.

Last updated: 2026-12-19

## Completed tasks

| Date | Task | Evidence |
|---|---|---|
| 2026-12-19 | Phase 0 audit: code, data, methodology. All README claims recomputed from raw data. | [docs/repository_audit.md](docs/repository_audit.md) |
| 2026-12-19 | Checksums for 77 tracked historical files, verified against git blobs. CI test added. | `results/HISTORICAL_CHECKSUMS.sha256`, `tests/test_historical_integrity.py` |
| 2026-12-19 | Phase 0 documents: roadmap, protocol, questions, hardware, status | `docs/` |
| 2026-12-19 | 19 candidate models verified on the Hugging Face Hub (SHA, license, gating, parameter count, config, generation config). Pinned in the registry. | `configs/models.yaml` |
| 2026-12-19 | `llmlab` package: registry, env detection, loader, memory estimator, NVML telemetry, timing, statistics, tracking, perf runner, analysis/validation, CLI | `src/llmlab/` |
| 2026-12-19 | Test suite 27 → 91 tests (CPU-only CI) + opt-in GPU end-to-end test (passed) | `tests/` |
| 2026-12-19 | Phase 2 validation run, 12/12 trials, validation passed | `results/runs/20261219T071738Z_perf_validation_1d0a3a/` |
| 2026-12-19 | Exploratory batch-scaling run, 18/18 trials | `results/runs/20261219T071927Z_explore_batch_scaling_qwen25_05b_926302/` |
| 2026-12-19 | Exploratory context-capacity run, SDPA vs eager (see below) | `results/runs/20261219T072622Z_capacity_context_qwen25_05b_436485/` |

## Pending tasks (next in dependency order)

1. Pre-register H2.1 (batch scaling) and run the confirmatory version.
2. Run `configs/experiments/perf_baseline_qwen25.yaml` (~1–2 h). This is the first Qwen2.5-1.5B FP16/BF16 attempt.
3. Execute the CPU-only and offload loader paths. Run a framework INT8/NF4-DQ check.
4. Decide on the Windows sysmem-fallback policy for capacity experiments (see Blockers).
5. Phase 3: add the HF `datasets` library, verify dataset licenses/protocols, build adapters (GSM8K, ARC, MMLU first).
6. Resolve OQ-1 (1.5B INT8 non-parameter allocation).

## Active experiments

None running.

## Blockers and decisions needed

| Item | Needed from the user |
|---|---|
| Windows **CUDA sysmem fallback** lets allocations exceed 4 GiB by spilling to system RAM (≈ 40× slower) instead of OOM | Decide whether capacity experiments should run with "Prefer No Sysmem Fallback" (NVIDIA Control Panel → Manage 3D settings → CUDA – Sysmem Fallback Policy, set for `python.exe`). Both regimes are now detected and reported separately. |
| Model downloads beyond the cached Qwen2.5 pair | Approval per model (sizes from `llmlab models download KEY`) |
| Gated models (Llama 3.2, Gemma 3) | License acceptance on the Hub + a local HF token (never committed) |
| Code-execution sandbox (Phase 9) | Approval to use Docker Desktop or WSL2 |
| Human verification of Telugu/Hindi items (Phase 10) | A fluent reviewer |

## Verified findings (from historical data, re-analysed)

* The README quantization table, the clock correlation (r = 0.916) and the power correlation (r = 0.967) reproduce exactly from raw CSVs.
* Strict accuracy 46% → 70% (0.5B vs 1.5B, both NF4): exact McNemar p = 0.023. This is a post-hoc test.
* The weight-memory model reproduces measured allocations within 0.12–1.08% (6 of 7 configurations).
* `randomized_fp16.csv` and `profiled_fp16_20261127_142235.csv` are byte-identical (one historical run was overwritten).

## Experimental results (framework runs, exploratory)

All results: Qwen2.5-0.5B-Instruct @ `7ae5576`, RTX 3050 Laptop 4 GiB, AC power, greedy decoding, exact-length synthetic inputs, n = 3 per cell unless noted. CIs are omitted where n < the gate.

**Validation run** (input 128/512, output 32):

| Config | Input | TTFT ms (mean ± SD) | TPOT ms | E2E tok/s | Peak alloc MiB | GPU energy J/token |
|---|---:|---:|---:|---:|---:|---:|
| FP16 | 128 | 87.9 ± 12.2 | 77.0 | 12.9 | 965 | 1.45 |
| FP16 | 512 | 127.5 ± 20.5 | 75.3 | 13.0 | 1,009 | 1.78 |
| NF4 | 128 | 114.5 ± 4.8 | 92.6 | 10.7 | 473 | 1.69 |
| NF4 | 512 | 185.0 ± 52.8 | 91.1 | 10.7 | 511 | 2.26 |

Load time: FP16 1.31 s (first load in process), NF4 4.29 s (quantised at load). Process-cold first generation (FP16): TTFT 699 ms vs ~86 ms warm.

**Batch scaling** (FP16, input 128, output 64):

| Batch | 1 | 2 | 4 | 8 | 16 | 32 |
|---|---:|---:|---:|---:|---:|---:|
| TPOT ms | 74.8 | 76.7 | 74.5 | 75.7 | 77.9 | 75.7 |
| E2E output tok/s | 13.3 | 26.0 | 53.6 | 103.9 | 196.6 | 390.5 |
| Mean GPU util % | 27 | 33 | 29 | 29 | 36 | 51 |
| GPU energy J/token | 1.60 | 0.84 | 0.40 | 0.27 | 0.18 | 0.13 |
| Peak additional MiB | 7 | 13 | 25 | 50 | 100 | 200 |

**Context capacity** (FP16, output 16, n = 2 per length, ascending, stop at first OOM):

| Attention | Input | TTFT ms | Peak alloc MiB | Peak additional MiB | Exceeds 4,096 MiB VRAM |
|---|---:|---:|---:|---:|---|
| sdpa | 1,024 | 218 | 1,123 | 165 | no |
| sdpa | 2,048 | 648 | 1,548 | 589 | no |
| sdpa | 4,096 | 2,324 | 3,176 | 2,217 | no |
| sdpa | 6,144 | 97,141 | 5,847 | 4,889 | **yes (sysmem fallback)** |
| sdpa | 8,192 | 152,942 | 9,553 | 8,594 | **yes (sysmem fallback)** |
| sdpa | 12,288 | OOM (requested 7.88 GiB) | n/a | n/a | n/a |
| eager | 1,024 | 210 | 1,096 | 137 | no |
| eager | 2,048 | 693 | 1,461 | 502 | no |
| eager | 4,096 | 1,947 | 2,874 | 1,915 | no |
| eager | 6,144 | 63,443 | 5,204 | 4,245 | **yes (sysmem fallback)** |
| eager | 8,192 | 101,792 | 8,439 | 7,480 | **yes (sysmem fallback)** |
| eager | 12,288 | OOM (requested 3.94 GiB) | n/a | n/a | n/a |

Observations (exploratory):

1. **Reproduction of history.** SDPA at 4,096 tokens: peak additional 2,217.2 MiB and peak allocation 3,175.9 MiB. The legacy run measured 2,217.2 and 3,176.5 MiB, so independent code reproduces the historical memory result.
2. **Sysmem fallback.** Above 4,096 tokens the Windows driver backs CUDA memory with system RAM instead of raising OOM. TTFT rises 40–65×. The capacity *within dedicated VRAM* is 4,096 tokens for both backends (among tested lengths), and 8,192 including fallback.
3. **Attention materialisation (H2.3).** The OOM allocation requests equal exactly heads × L² × 4 B (SDPA: 14 × 12,288² × 4 B = 7.875 GiB) and heads × L² × 2 B (eager: 3.94 GiB). In this configuration SDPA materialises full FP32 attention scores and uses **more** memory than eager. This is consistent with the PyTorch math backend. The dispatch reason (mask, GQA, dtype) is not yet verified.

## Research hypotheses (see [docs/research_questions.md](docs/research_questions.md))

| ID | Hypothesis | Status |
|---|---|---|
| H1.1 | Analytical weight-memory model within ±2% | Exploratory support |
| H2.1 | Batch-1 decode is host-bound (TPOT invariant to batch) | Exploratory support |
| H2.2 | TPOT is sensitive to CPU power state | Open |
| H2.3 | Long-context memory dominated by attention materialisation | Exploratory support (mechanism evidence from OOM sizes) |
| H2.5 | Windows sysmem fallback replaces OOM with a > 10× slowdown | Observed (platform property) |
| H2.4 | KV-cache effect < 10% for short prompts | Open |
| H3.1 | NF4 loss < gain from 3× parameters | Open |
| H4.1 | Strict scoring penalises larger models more | Exploratory support (post hoc) |

## Hardware limitations

* About 3.3 GiB of VRAM is usable, and RAM is often down to about 2 GiB free (other applications). Disk free is 16.8–19 GiB and fluctuates.
* No Triton (no `torch.compile`), no FlashAttention-2, no FP8, no native vLLM.
* The Windows driver spills CUDA memory to system RAM instead of raising OOM (sysmem fallback). Capacity results must say which regime they are in.
* The laptop's power and thermal state is a confounder. AC state is captured automatically. Windows power mode must be logged manually (current runs: **not recorded**).

## Next steps

The highest-value next experiment needs no downloads: a **pre-registered confirmatory test of H2.1** extended to Qwen2.5-1.5B NF4, with 20 repetitions and 3 independent load sessions. It turns the clearest exploratory signal into a defensible result, and it decides whether later latency comparisons must control for CPU state (H2.2).
