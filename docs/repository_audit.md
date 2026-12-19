# Repository Audit

| | |
|---|---|
| Audited commit | `503d446` ("feat: build reproducible LLM engineering and evaluation lab") |
| Audit date | 2026-12-19 |
| Method | Read every tracked source file. Re-loaded every result CSV with pandas. Recomputed the headline claims from raw data. Hashed all evidence. Compared local HF-cache revisions with the Hub. |
| Scope | `src/`, `evaluation/`, `tests/`, `datasets/`, `results/`, `reports/`, `docs/`, CI, dependency files |

Severity scale: **High** means it affects the validity of a published claim or the integrity of evidence. **Medium** means it limits reproducibility or interpretation. **Low** covers hygiene items.

---

## 1. Inventory

### 1.1 Source code (legacy, all still functional)

| File | Purpose | Notes |
|---|---|---|
| `src/inference.py` | Interactive FP16 inference. Defines `load_model()`, used by most scripts. | Hard-coded `MODEL_ID`, `DEVICE="cuda"`. No revision pin. |
| `src/model_inspector.py` | Prints architecture/tokenizer/VRAM info. | Read-only utility. |
| `src/benchmark.py` | Randomized repeated FP16 benchmark (4 prompts × 5 reps). Defines `benchmark_prompt()`, used by four scripts. | Writes the fixed filename `randomized_fp16.csv` (see A1). |
| `src/kv_cache_benchmark.py` | Paired cache on/off comparison. | Fixed output filenames. |
| `src/ttft_benchmark.py` | TTFT/TPOT/ITL via a timing streamer. | Timing method is valid (see §3.2). |
| `src/context_scaling_benchmark.py` | Input length 128–4096, OOM recorded as status. | `VALIDATION_MODE` must be changed by editing code. |
| `src/quantization_benchmark.py` | FP16/INT8/NF4/NF4-DQ for 0.5B. | Verifies quantized layer counts (good practice). |
| `src/model_comparison.py` | 0.5B vs 1.5B. Monkey-patches `benchmark.MODEL_ID`. | `local_files_only=True` (good). |
| `evaluation/build_dataset.py` | Generates the 50-item custom dataset. | Deterministic, with assertions. |
| `evaluation/scorer.py` | Strict exact/numeric/choice/case-sensitive scoring. | Strictness is deliberate and documented. |
| `evaluation/run_evaluation.py` | Quality evaluation with per-item raw output. | Stores raw responses (good). |
| `reports/generate_figures.py` | 8 figures from CSVs. | Hard-coded `Asia/Kolkata` timezone (A3). |
| `run_profiled_benchmark.ps1` | **Empty file (0 bytes).** | See A2. |
| `main.py` | `uv init` placeholder. | Not used. |

### 1.2 Data and results

Row counts below were recomputed with pandas. Naive line counts overstate them because responses contain embedded newlines.

| Group | Files | Rows (measured trials) | Model(s) | Notes |
|---|---|---|---|---|
| Sequential baseline | `baseline_fp16.csv` | 20 | 0.5B FP16 | No timestamps |
| Randomized / profiled | `randomized_fp16.csv`, `profiled_fp16_20261127_142235.csv` | 20 (same data in both files) | 0.5B FP16 | **Byte-identical** (A1) |
| GPU telemetry | `gpu_telemetry.csv` (264 samples, 13:02–13:06), `gpu_telemetry_20261127_142235.csv` (299 samples) | n/a | n/a | ~1 s `nvidia-smi` sampling |
| KV cache | `kv_cache_benchmark.csv` (40), `kv_cache_paired.csv` (20 pairs) | 40 | 0.5B FP16 | |
| TTFT | `ttft_benchmark.csv` (20), `token_timings.csv` (2,400 ITLs) | 20 | 0.5B FP16 | |
| Context scaling | `context_scaling_full.csv` (27), validation (5) | 27, all success | 0.5B FP16, SDPA | |
| Quantization | `quantization_{fp16,int8,nf4,nf4_double}_{full,validation}*.csv` | 12 per config | 0.5B | |
| Model comparison | `comparison_*` | 4–12 per file | 0.5B, 1.5B | 1.5B INT8 and NF4-DQ@128 are validation-only |
| Quality | `results/quality/*` | 50 per model (+5 validation) | 0.5B NF4, 1.5B NF4 | |
| Untracked archives | `results/{model_comparison_full,quality_full,quality_validation}.zip` | n/a | n/a | Gitignored. Verified to be byte-identical copies of tracked files. |

Every tracked file under `results/` and `datasets/` (77 files) is now hashed in `results/HISTORICAL_CHECKSUMS.sha256`. `tests/test_historical_integrity.py` checks the hashes on every test run. The hashes were confirmed against the committed git blobs, so they also verify on a fresh Linux CI checkout.

### 1.3 Model revisions

The local HF cache holds `Qwen2.5-0.5B-Instruct@7ae557604adf…` and `Qwen2.5-1.5B-Instruct@989aa7980e4c…`. On 2026-12-19 both were identical to the Hub `main` revision. The legacy code did not pin revisions, so it is **probable but not provable** that the historical runs used these revisions. `configs/models.yaml` now pins them.

---

## 2. Verification of published claims (README "Key Results")

| Claim | Recomputed from raw data | Status |
|---|---|---|
| NF4-DQ reduces model allocation by 54.01% | 949.42 → 436.63 MiB = 54.01% | **Verified** (allocation only. Not end-to-end peak memory.) |
| GPU clock vs throughput Pearson r = 0.916 | r = 0.916 (n = 20 matched windows, 4–18 samples each). Power r = 0.967. | **Verified.** Observational: n = 20, single session, no causal claim. |
| KV cache: 4.8% aggregate throughput improvement | Aggregate 16.07 → 16.84 tok/s. **Median latency is higher with cache** (8.14 vs 7.84 s). Paired median speedup 1.06×, 4 of 20 pairs < 1. | **Not statistically established** (A5) |
| Context scaling up to 4,096 tokens | 27/27 success up to 4,096 | **Verified.** It is the largest length *tested*, not a capacity limit. |
| Strict accuracy 46% → 70% | 23/50 → 35/50. Exact McNemar p = 0.023 (18 vs 6 discordant). Post-hoc, exploratory. | **Verified**, with interpretation caveat (A6) |
| 100 measured inference runs (quality) | 2 × 50 | Verified |
| 27 passing unit tests | 27 (20 scorer + 7 dataset) | Verified. Now 88 tests, 1 opt-in. |
| Quantization table (MiB, tok/s) | All four rows reproduce exactly | Verified |

---

## 3. Findings

### 3.1 Evidence integrity

**A1 (High). One historical run was overwritten.** `results/randomized_fp16.csv` is byte-identical to `results/profiled_fp16_20261127_142235.csv` (SHA-256 prefix `d2fb83082140` for both). `benchmark.py` writes to a fixed filename. The original randomized run was most likely replaced when the benchmark was re-run during the profiled session. The legacy scripts `kv_cache_benchmark.py` and `ttft_benchmark.py` have the same overwrite behaviour. *Consequence:* README Figure 1 ("Sequential vs Randomized") compares the sequential baseline with the **profiled** session. That session contains a documented clock-throttling episode (7.2–29.1 tok/s). The comparison is real data, but it is not a clean randomization comparison. *Mitigation:* evidence checksums are in place. New experiments write to unique, append-only run directories (`results/runs/<UTC>_<name>_<id>/`).

**A2 (Medium). The telemetry-collection script is empty.** `run_profiled_benchmark.ps1` is 0 bytes, so the procedure that produced both telemetry CSVs cannot be reproduced. `gpu_telemetry.csv` (13:02–13:06) cannot be matched to a benchmark file, because `baseline_fp16.csv` has no timestamps. Its provenance is undetermined. *Mitigation:* NVML telemetry is now built into the runner (`llmlab.telemetry`).

**A3 (Low). Timezone assumption.** `generate_figures.py` converts benchmark timestamps to `Asia/Kolkata` and compares them with naive `nvidia-smi` local timestamps. That is correct only on a host set to IST. The figure still reproduces on this machine.

### 3.2 Timing accuracy

* All legacy benchmarks bracket `generate()` with `torch.cuda.synchronize()` and `time.perf_counter()`. This is correct.
* The `TimingStreamer` TTFT method is **valid**. Transformers 4.57 calls `streamer.put(next_tokens.cpu())`, and the `.cpu()` copy synchronises (verified in `generation/utils.py`). TTFT includes prefill, first-token sampling and the device-to-host copy.
* `tokens_per_second` in the legacy CSVs is end-to-end (prefill + decode) divided by output tokens. It is not decode throughput.
* 75% of legacy throughput trials hit the 128-token limit. The other 25% (the short "reasoning" prompt) stop early, so throughput varies with output length across categories.

### 3.3 Statistical validity

* **A8 (High). Uncontrolled hardware state.** In the profiled session, throughput varied 4× (7.23–29.10 tok/s) at a fixed workload. Power state, AC/battery and Windows power mode were not recorded. Comparisons *between sessions* (for example quantization runs from 21:03 to 21:13 against KV-cache runs at 18:03) are confounded by this drift.
* Sample sizes are 3–5 per cell, with no confidence intervals. `ttft_summary.csv` reports p95 from n = 5.
* **A5. KV cache.** The aggregate-throughput gain is within the observed between-trial variability, and median latency points the other way. At ~40 input + 128 output tokens, recomputing without a cache is cheap on a GPU, so a small true effect is plausible. The experiment cannot resolve it.
* **A6. Quality comparison.** Strict scoring conflates correctness with format compliance. 5 of the 6 Qwen-1.5B AI/ML "failures" are correct letters followed by option text (`'C. Quantization'`). A **post-hoc** lenient multiple-choice extraction (exploratory, not a replacement for the strict score) gives 1.5B AI/ML 90% (strict 40%) and 1.5B overall 80% (strict 70%). 0.5B is unchanged at 46%. Paired McNemar p = 0.0002 under lenient scoring. The README category table ("AI/ML 80% vs 40%") therefore reflects formatting behaviour more than knowledge.
* Validation subsets overlap the full evaluation sets. This is already disclosed in the README.

### 3.4 Context scaling and memory

**A4 (Medium, open research question).** With `attn_implementation=sdpa`, the extra peak allocation at 4,096 input tokens is **2,217 MiB**. The theoretical FP16 KV cache is **48 MiB**. Mean TTFT grows 42× for a 32× longer input (73 → 3,105 ms), which is superlinear. Both point to quadratic attention-score materialisation. A plausible but **unverified** mechanism: when there is an explicit attention mask plus grouped-query attention, PyTorch SDPA falls back to the math kernel. This becomes hypothesis H2.3. *Follow-up (2026-12-19, `results/runs/20261219T072622Z_capacity_context_qwen25_05b_436485/`):* the framework reproduced the 2,217 MiB figure exactly. The 12,288-token OOM requested heads × L² × 4 B (7.875 GiB) under SDPA, which points to FP32 score materialisation. The same run found that the Windows driver spills to system RAM above 4 GiB instead of raising OOM (H2.5, see hardware_constraints.md).

Memory handling in the legacy code is otherwise sound: cleanup after each configuration, OOM recorded as a status in context scaling, and quantized layer counts verified.

**Memory model validation (new, derived from historical data).** An analytical estimator was built on one observation: bitsandbytes leaves embeddings/LM head in the compute dtype and adds per-block constants. It reproduces the historical measured allocations within 0.12–1.08% for six of the seven configurations (`tests/test_memory.py`):

| Model | Quantization | Estimate (MiB) | Measured allocation (MiB) | Deviation |
|---|---|---:|---:|---:|
| Qwen2.5-0.5B | none (FP16) | 942.3 | 949.4 | −0.75% |
| Qwen2.5-0.5B | INT8 | 601.0 | 602.6 | −0.27% |
| Qwen2.5-0.5B | NF4 | 451.6 | 452.2 | −0.12% |
| Qwen2.5-0.5B | NF4-DQ | 435.7 | 436.6 | −0.21% |
| Qwen2.5-1.5B | NF4 | 1148.0 | 1159.6 | −1.00% |
| Qwen2.5-1.5B | NF4-DQ | 1089.8 | 1101.7 | −1.08% |
| Qwen2.5-1.5B | INT8 | 1694.8 | 1737.1 | −2.44% |

Qwen2.5-1.5B INT8 is the exception. Its allocated memory exceeds the estimate by 2.4%, but the HF parameter footprint (1694.9 MiB) matches the estimate within 0.01%. The gap is ~42 MiB of non-parameter CUDA allocation that survives loading. For 0.5B INT8 the same gap is only 1.5 MiB, and its source is unidentified (open question OQ-1). Side observation: `get_memory_footprint()` reports 430.4 MiB for both NF4 and NF4-DQ (0.5B), so it ignores 4-bit quantization constants. Measured allocation is the better ground truth for 4-bit models.

### 3.5 Configuration, dependencies and reproducibility

* Configuration lives in module constants. Validation mode in context scaling requires a code edit. `model_comparison.py` overrides `benchmark.MODEL_ID` at runtime (works, but fragile).
* The legacy `precision` column records the dtype of the *first parameter*. For quantized models that is the FP16 embedding, so NF4 rows say `torch.float16`. The `configuration` column disambiguates.
* `uv.lock` pins the environment (torch 2.11.0+cu128, transformers 4.57.6, bitsandbytes 0.50.2). CI ignores the lock and installs nothing, which works only because the legacy tests are stdlib-only.
* HF `datasets` is **not installed**. `import datasets` currently resolves to the repository's own `datasets/` directory as a namespace package. Phase 3 must add the real library explicitly.
* No revision pinning or environment capture was stored with results. Git commit, package versions and hardware were not recorded per run.
* Triton is unavailable on this Windows install (`torch` warns at import), so `torch.compile` GPU kernels and some fused paths are unavailable.

### 3.6 Tests and documentation

* 27 tests covered the scorer and dataset only, with no coverage of benchmarking code. There are now 88 tests (memory model vs history, stats, registry, tracking/resume, planning, validation, timing, telemetry aggregation, evidence integrity) plus an opt-in GPU end-to-end test.
* The analysis docs are honest about limitations. `docs/quality_evaluation_analysis.md` is not linked from the README.
* The README's "27 tests" badge is static.

---

## 4. Reusable components (kept, not rewritten)

| Legacy component | Reuse in `llmlab` |
|---|---|
| `TimingStreamer` (ttft_benchmark) | Same method in `llmlab.timing`, made transformers-free for CI |
| Quantized-layer verification (quantization_benchmark) | Same check in `llmlab.loader` |
| OOM-as-status pattern (context_scaling) | Generalised to all phases (load and generate) |
| Synthetic source passage (context_scaling) | `llmlab.workloads.SOURCE_TEXT` (comparability) |
| `KV_BYTES_PER_TOKEN = 12288` | Derived from registry config. Equality is unit-tested. |
| Strict scorer + dataset | Unchanged. The Phase 3 adapters will extend it. |
| Randomized ordering with fixed seed | Generalised with derived per-group seeds |

All legacy scripts remain runnable and unchanged.

## 5. Missing research capabilities (pre-audit)

These did not exist before this work: multi-model registry, revision pinning, environment capture, CI-safe statistics with CIs and sample-size gates, append-only tracking and resume, NVML telemetry with clock-event reasons and energy, CPU/RAM telemetry, standard benchmarks (GSM8K, ARC, MMLU …), factuality, RAG, agents, code execution sandbox, multilingual, fine-tuning, robustness, alternative engines, and a dashboard. Status by phase is tracked in [implementation_status.md](implementation_status.md).
