# Implementation Status

The three levels are kept strictly separate:

* **Implemented**: the code exists.
* **Tested**: automated tests cover it (unit tests run in CI. *GPU-IT* is the opt-in GPU integration test `LLMLAB_RUN_GPU_TESTS=1`).
* **Executed**: it ran on the real hardware and produced recorded results under `results/`.

Last updated: 2026-12-19.

## Phase overview

| Phase | Implemented | Tested | Executed | Notes |
|---|---|---|---|---|
| 0 Audit | n/a | n/a | yes | `docs/repository_audit.md` |
| 1 Multi-model framework | core | yes | partial | Only GPU paths executed. See below |
| 2 Inference performance | core + guards + preflight + confirmatory analyses (2B/2C/2E) | yes | validation, 2 exploratory runs, 2D diagnostic | 2B, 2C and 2E pre-registered, **not executed** (waiting for AC power) |
| 3 Reasoning benchmarks | registry, adapters, extraction, IFEval subset, metrics | unit (synthetic) | **no** | No datasets downloaded; IFEval subset not validated against the reference |
| 4 Factuality | no | no | no | |
| 5 Quantization research | legacy (0.5B, 1.5B) + framework support | yes | legacy | No accuracy-side Pareto yet |
| 6 Long context | legacy scaling + capacity mode | yes | legacy | Needle/LITM not started |
| 7 RAG | no | no | no | |
| 8 Agents/tools | no | no | no | |
| 9 Coding | no | no | no | Needs an isolated sandbox decision |
| 10 Multilingual | no | no | no | Needs human-verified items |
| 11 Fine-tuning | no | no | no | |
| 12 Robustness | no | no | no | |
| 13 Engines | no | no | no | vLLM excluded on Windows |
| 14 Statistics | core (describe, CIs, bootstrap, McNemar, permutation, Holm) | yes | used in audit | Power analysis helpers pending |
| 15 Tracking | core (manifest, JSONL, telemetry, resume, checksums) | yes | yes | SQLite/Parquet index not needed yet |
| 16 Dashboard | no | no | no | |
| 17 Docs/paper | protocols, findings, threats, reproduction guide | n/a | n/a | No confirmatory conclusions yet |

## Phase 1 detail

| Capability | Module | Implemented | Tested | Executed |
|---|---|---|---|---|
| Model registry (19 Hub-verified entries, pinned SHAs, licenses) | `configs/models.yaml`, `llmlab.registry` | yes | unit | yes (`models list`) |
| Hardware/software/git detection | `llmlab.env` | yes | indirectly | yes (`llmlab env`, every manifest) |
| Compatibility validation | `llmlab.loader.check_compatibility` | yes | unit (config rules) | yes |
| Revision pinning, offline-only loading | `llmlab.loader` | yes | GPU-IT | yes |
| Precision FP16 | loader | yes | GPU-IT | **yes** |
| Precision BF16 / FP32 | loader | yes | no | **no** |
| Quantization NF4 | loader | yes | no | **yes** (perf_validation) |
| Quantization INT8 / NF4-DQ (framework path) | loader | yes | no | **no** (legacy scripts only) |
| Tokenizer management, pad-token fallback | loader | yes | GPU-IT | yes |
| Chat-template rendering incl. model kwargs (Qwen3 `enable_thinking`) | `loader.format_chat` | yes | **no** | **no** (perf uses token-exact inputs) |
| Vendor generation config recorded and neutralised | loader | yes | GPU-IT | yes |
| GPU execution | loader | yes | GPU-IT | yes |
| CPU-only execution | loader | yes | no | **no** |
| CPU/GPU offload (`device_map=auto`, `max_memory`) | loader | yes | no | **no** |
| Remote inference | none | **no** | no | no |
| Memory estimation (weights, KV, fit verdict) | `llmlab.memory` | yes | unit, against 7 historical measurements | yes |
| OOM recording (load + generate) | `experiments.perf` | yes | unit (records/summary) | generate-phase OOM: **yes** (capacity run). Load-phase OOM: not yet |
| Sysmem-fallback detection (`exceeds_dedicated_vram`) | `experiments.perf`, `analysis` | yes | unit | yes (derived for the capacity run, raw flag from later runs) |
| Model unloading / CUDA cleanup | `loader.unload`, `memory.cuda_cleanup` | yes | GPU-IT | yes |
| Resumable experiments | `tracking`, `perf.run` | yes | unit + GPU-IT | yes (GPU-IT) |
| Download management (size, disk check, `--yes`) | `cli models download` | yes | no | dry run only |

## Phase 2 detail

| Metric / feature | Implemented | Tested | Executed |
|---|---|---|---|
| Load time (with in-process load index) | yes | GPU-IT | yes |
| TTFT, TPOT, ITL (raw), prefill, decode, E2E | yes | unit + GPU-IT | yes |
| Input/output tokens per second | yes | unit | yes |
| Peak allocated / reserved / additional VRAM | yes | GPU-IT | yes |
| System RAM, process RSS, CPU utilisation | yes | unit (aggregation) | yes |
| GPU util, temperature, power, clocks, P-state, clock-event reasons | yes | unit (aggregation) | yes |
| Energy per output token (NVML counter, power-integration fallback) | yes | unit | yes (counter) |
| Cold probe / warm-up / measured separation | yes | GPU-IT | yes |
| Randomised group and trial order (seeded) | yes | unit | yes |
| Gated p50/p90/p95, SD, t-CI, bootstrap CI | yes | unit | yes |
| Batch-size variable | yes | GPU-IT | yes (exploratory, 1–32) |
| KV-cache on/off variable, blocked (paired) ordering | yes | unit | **no** (2E pre-registered) |
| Sampling configuration variable | yes | no | **no** |
| Attention implementation variable (sdpa/eager) | yes | no | yes (capacity run) |
| Maximum successful context (capacity mode, two definitions) | yes | unit | yes (context). Batch capacity not yet |
| Automatic result validation | yes | unit | yes |
| Graceful interruption (status `interrupted`, resumable) | yes | no | **no** |
| Environment preflight per session and group; manual fields | yes | unit + GPU-IT | yes (GPU-IT, `llmlab preflight`) |
| Direct spill (Windows PDH shared usage) per trial | yes | unit + GPU-IT | yes (validated with a 4 GiB allocation; GPU-IT) |
| AC-power requirement, thermal cool-down, trial timeout, memory-preflight skip, low-RAM stop | yes | unit (statuses) | **no** (not yet exercised under failure) |
| Warm-up of every condition | yes | no | **no** |
| SDPA backend selection (`sdpa_backend`) | yes | unit (labels, validation) | yes (2D diagnostic, routing verified) |
| Attention diagnostics (call spy, backend dispatch, kernels, memory theory) | yes | unit (classifier, theory) | **yes** (2D) |
| Decode profiling (bandwidth, launch cost, kernel time, streamer, cuDNN decode) | yes | compiled only | **no** |
| Confirmatory analyses 2B / 2C / 2E | yes | unit (synthetic data) | **no** |

## Known limitations of the current implementation

* Prefill latency is reported as TTFT (it includes first-token sampling). A separate forward-only prefill timer is not implemented.
* Only the `cold_probe` of the first group in a process is process-cold.
* Energy is GPU-board only.
* Capacity mode stops at the first OOM per group. It does not bisect between the last success and the first failure.
* NVML utilisation is driver-averaged. Trials shorter than ~1 s have few telemetry samples, and each record stores its sample count.
* OQ-1 (Qwen2.5-1.5B INT8 non-parameter allocation) is unresolved, and the test asserts footprint rather than allocation for that case.
