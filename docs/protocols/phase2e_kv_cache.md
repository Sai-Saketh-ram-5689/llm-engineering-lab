# Pre-registration: Phase 2E, KV-cache reassessment (paired design)

| | |
|---|---|
| Status | **Pre-registered** before data collection |
| Registered | 2026-12-19 |
| Configs | `configs/experiments/kv_cache_2e_05b_fp16.yaml`, `configs/experiments/kv_cache_2e_15b_nf4.yaml` |
| Analysis | `src/llmlab/confirmatory/kv_cache.py` (tested on synthetic data: `tests/test_confirmatory_kv.py`) |

## 1. Background

The original README claimed the KV cache gave a speed-up. The Phase 0 audit recomputed the legacy
data and did **not** reproduce that claim. Median latency was higher with the cache (8.14 s vs 7.84 s),
the paired median ratio was 1.06×, and only 4 of 20 pairs favoured the cache. The legacy design had
no controlled output length, unmatched prompts and no randomization. This study replaces it.

## 2. Question

When does `use_cache=True` reduce or increase end-to-end generation latency and memory, as a function
of prompt length, generation length, batch size and model size, under HF Transformers `generate`?

## 3. Design

| Factor | Levels |
|---|---|
| Model × weights | Qwen2.5-0.5B-Instruct FP16; Qwen2.5-1.5B-Instruct NF4 (FP16 compute); SDPA default dispatch |
| Prompt tokens | 32, 512 (synthetic, identical within a pair) |
| Generated tokens | 32, 128 (forced exactly: `min_new_tokens = max_new_tokens`) |
| Batch size | 1, 4 |
| KV cache | on, off (**paired factor**) |

* 8 cells × 2 cache settings × **10 repetitions** per model (160 trials per model, 320 in total).
* **Pairing and order:** `block_on: [use_cache]`. A cell's cache-on and cache-off trials for the same
  repetition run back to back, in random order within the pair. Pairs run in random order
  (seeds 2026121931 and 2026121932). Each model is a separate run, loaded once. The cold probe,
  2 warm-ups and 1 warm-up per distinct condition (including both cache settings) are excluded.
* Greedy decoding, so a pair produces identical tokens whether the cache is on or off (verified by `output_length_ok`).
* Guards: AC power required, cool-down at ≥ 80 °C, 300 s trial timeout, memory preflight skip.

**Repetitions, justified.** The primary test is an exact-style sign-flip permutation test on paired
log-latencies. With n pairs, its smallest attainable two-sided p is 2/2ⁿ. With Holm over the 8 cells of a
model, the first comparison needs p < 0.05/8 = 0.00625, which requires n ≥ 9. We use n = 10
(minimum p ≈ 0.002). Exploratory CVs of E2E were ≤ 6.4%, so 10 pairs resolve geometric-mean ratios
of about ±4% (95% CI). Expected runtime: no-cache trials at 512 + 128 tokens and B = 4 recompute the full
sequence at every step and may take tens of seconds (0.5B) to minutes (1.5B NF4). The total is
estimated at 1–2.5 hours.

## 4. Hypotheses

* **H-E1 (directional).** For prompt 512 and generation 128, at both batch sizes and for both models,
  the cache reduces E2E latency (geometric-mean ratio cache / no-cache < 1, Holm-adjusted p < 0.05).
  This is 4 of the 16 cells.
* **H-E2 (no directional prediction).** For prompt 32, generation 32 and B = 1 (closest to the
  legacy setting), we estimate the ratio and test it two-sided. The legacy data suggested the cache
  might be slower here, but that evidence is confounded, so no direction is predicted.
* All other cells: two-sided tests, reported as estimates with 95% CIs.
* Memory (descriptive): peak allocated and peak additional memory with and without the cache.
  [I] The KV cache adds 12 KiB per token per sequence for the 0.5B model and 28 KiB for the 1.5B model
  (FP16). Without the cache, each step recomputes activations for the whole sequence. Which effect
  dominates the peak is an open question, reported without a prediction.

## 5. Analysis

* Primary metric: E2E latency per trial (the whole batch finishes together).
* Effect size per cell: geometric mean of the paired ratios (cache / no-cache), with a 95% bootstrap CI
  (10,000 resamples of the pairs, seed 20261219), plus Cohen's d_z on log ratios and the number of pairs
  in which the cache was faster.
* Test: sign-flip permutation test (20,000 resamples) on paired log E2E. Holm correction within each
  model's family of 8 cells.
* Decision per cell: "cache faster" or "cache slower" if Holm-adjusted p < 0.05 (direction from the
  ratio), otherwise "no difference detected" (with its CI; this is not evidence of equivalence).
* Secondary metrics, as paired medians: TTFT, TPOT, peak allocated and additional memory, and energy per token.

## 6. Exclusions, failures and stopping

* A pair is dropped from analysis, and listed with its reason, if either trial is not `success`,
  generated the wrong length, or shows direct or inferred sysmem spill. No other exclusions;
  no outlier removal.
* A cell whose no-cache trials time out (> 300 s) is reported as "no-cache exceeded the time limit"
  with the observed cache-on latency.
* Fixed n. No interim decisions. Interrupted runs are resumed with `--resume`.

## 7. Deviations

* 2026-12-19, before any data: the 1.5B NF4 config was drafted with 6 repetitions and changed to 10,
  and Holm was set per model instead of across 16 cells. Reason: with 6 pairs the minimum
  attainable p (0.031) could never pass Holm, so the design could not have reached a decision. Both
  changes were made before the protocol was committed, and are recorded here for transparency.
* 2026-12-21, after data collection began (no analysis seen): the first 0.5B FP16 session (`723a5a`, 57 measured trials) stopped when AC power was lost. Two identical processes were then launched by mistake and overlapped on the GPU; those two runs (`e0e8a1`, `64e827`) are quarantined and excluded from analysis. The interrupted run is resumed in place under section 6. Hypotheses, n and analysis are unchanged. Details: `docs/integrity/2026-12-21_phase2e_concurrent_launch.md`.
