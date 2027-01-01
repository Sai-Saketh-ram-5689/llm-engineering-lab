# Research Questions and Hypotheses

Status legend:

* **Open**: question defined, no data.
* **Exploratory support**: post-hoc or small-n observations are consistent with the hypothesis. Not a finding.
* **Pre-registered**: confirmatory design fixed (metric, analysis, n, exclusions) and committed before data collection.
* **Confirmed / Not supported**: a confirmatory result exists.

These questions concern behaviour on one specific consumer platform (hardware_constraints.md). The project makes **no novelty claim**. Several questions replicate known effects under a 4 GiB VRAM constraint, which is useful as a reproducible local characterisation. Related-work review is pending (Phase 17) before any claim of contribution.

---

## RQ1: Memory cost of precision and quantization

*How much GPU memory do FP16, BF16, INT8, NF4 and NF4-DQ need for small decoder LMs, and can it be predicted analytically?*

* **H1.1** Resident weight memory equals the embedding parameters at compute-dtype width plus the remaining parameters at the quantized width (with block constants), within ±2%.
  *Status:* **Exploratory support.** Six of seven historical configurations fall within 0.12–1.08%. Qwen2.5-1.5B INT8 deviates by −2.44% on allocation but only 0.01% on parameter footprint (OQ-1). Confirmatory test: predict, before loading, the allocation for models that have never been loaded (Qwen3, SmolLM2, TinyLlama).

## RQ2: Inference dynamics on a host-limited laptop platform

* **H2.1** At batch 1, decode latency for sub-2B models on this platform is bound by the host (Python/launch overhead), not the GPU. Prediction: TPOT is nearly invariant to batch size up to the memory limit.
  *Status:* **Exploratory support** (2026-12-19, n = 3 per batch size). TPOT was 74.8 ms at batch 1 and 75.7 ms at batch 32, while GPU utilisation stayed ≤ 51%.
  *Status update (2026-12-19):* **Pre-registered** as Phase 2B hypotheses H-B1 to H-B3 (throughput, TPOT and energy ratios between B = 32 and B = 1; 3 configurations; 9 tests with Bonferroni-adjusted session-stratified bootstrap CIs) and diagnostic H-B4 (GPU kernel time < 50% of the decode step). The committed design (3 sessions × 10 repetitions) replaces the earlier uncommitted draft (20 repetitions, 3 load sessions). See [protocols/phase2b_batch_scaling.md](protocols/phase2b_batch_scaling.md). **Not yet run:** the confirmatory runs require AC power.
* **H2.2** Batch-1 TPOT is more sensitive to CPU power state (Windows power mode) than to GPU clock frequency. *Status:* Open. It would explain part of the historical 4× throughput variability.
* **H2.3** Long-context prefill memory is dominated by attention-score materialisation, not by the KV cache. Prediction: peak additional memory grows about quadratically in input length, and `eager` and `sdpa` differ in capacity. *Status:* **Exploratory support, strengthened 2026-12-19.** Historical data showed +2,217 MiB at 4,096 tokens vs 48 MiB of KV, and the framework reproduced it (2,217.2 MiB). At 12,288 tokens the OOM allocation requests equal heads × L² × 4 B for `sdpa` (7.875 GiB) and heads × L² × 2 B for `eager` (3.94 GiB). Both materialise full score matrices, and SDPA does so in FP32 and uses more memory than eager at 4,096 tokens (peak 3,176 vs 2,874 MiB). **Mechanism diagnosed (Phase 2D, exploratory, 2026-12-19):** Transformers passes `enable_gqa=True` with no mask. FlashAttention is not compiled into the Windows wheel, the memory-efficient kernel rejects GQA head counts, and MATH precedes cuDNN in dispatch priority. Default SDPA therefore runs the FP32 math path. cuDNN attention is eligible and output-equivalent (32/32 greedy tokens), and needs 191 vs 2217 MiB at 4,096 tokens. See [phase2d_attention_memory.md](phase2d_attention_memory.md).
* **H-C1** (new, pre-registered for Phase 2C) With cuDNN SDPA, Qwen2.5-0.5B FP16 and 1.5B NF4 stay within dedicated VRAM up to 8,192 tokens (practical capacity 8,192). With default SDPA, direct spill starts at ≤ 6,144 tokens and practical capacity is ≤ 5,120. *Status:* **Pre-registered**, not run. See [protocols/phase2c_oversubscription.md](protocols/phase2c_oversubscription.md).
* **H2.5** (new) On Windows, allocations beyond dedicated VRAM succeed through driver sysmem fallback, and latency degrades by more than an order of magnitude instead of failing. *Status:* **Observed** (TTFT 40–65× at 6,144–8,192 tokens, n = 2). This is a platform property, not a model property. It has to be controlled in every capacity experiment. Since 2026-12-19, spill is **measured directly** per trial from the Windows `GPU Process Memory\Shared Usage` counter (validated: +384 MiB shared when allocating 4 GiB).
* **H2.4** For short prompts (≤ 64 input tokens, 128 output), disabling the KV cache changes E2E latency by < 10%. *Status:* **Pre-registered** as Phase 2E (H-E1 directional for 512 + 128 tokens; H-E2 two-sided for 32 + 32 tokens, B = 1). Blocked pairs, 10 per cell, sign-flip permutation test with Holm within each model. The pair count follows from the minimum attainable p-value (see protocol §3). See [protocols/phase2e_kv_cache.md](protocols/phase2e_kv_cache.md). Not yet run.

## RQ3: Capability versus efficiency under a fixed memory budget

* **RQ3** Under identical VRAM limits, does a larger quantized model (e.g. Qwen2.5-1.5B NF4, ~1.15 GiB) outperform a smaller full-precision model (Qwen2.5-0.5B FP16, ~0.95 GiB) on standard benchmarks, and at what latency and energy cost?
  *Status:* Open. The historical custom-set result (70% vs 46% strict, different precisions) motivates it. It needs Phase 3 benchmarks with matched precision ablations.
* **H3.1** Accuracy loss from NF4 relative to FP16 is smaller than the accuracy gain from tripling parameter count (0.5B → 1.5B). *Status:* Open.

## RQ4: Format compliance versus correctness

* **H4.1** Strict-format scoring underestimates larger instruction-tuned models more than smaller ones, because larger models add more explanatory text. *Status:* **Exploratory support (post hoc).** Lenient multiple-choice extraction raises Qwen2.5-1.5B from 40% to 90% on AI/ML items and leaves Qwen2.5-0.5B unchanged. This must be re-tested on standard benchmarks with pre-specified extraction rules.

## RQ5: Factuality and abstention (Phase 4)

* **RQ5** How do model size and quantization affect hallucination rate, abstention precision/recall and calibration on unanswerable and false-premise questions? *Status:* Open.

## RQ6: Long-context robustness (Phase 6)

* **RQ6** How does retrieval accuracy depend on needle position and context length within the memory-feasible range (≤ 4k–8k tokens on this GPU)? Does lost-in-the-middle behaviour appear at these short lengths? *Status:* Open.

## RQ7: Retrieval-augmented generation (Phase 7)

* **RQ7** Does RAG with a small generator close the gap to a larger closed-book model on matched questions, and what end-to-end latency does it add? *Status:* Open.

## RQ8: Tool use (Phase 8)

* **RQ8** How reliably do sub-4B models select tools and produce schema-valid arguments, natively and with prompted tool selection? *Status:* Open.

## RQ9: Multilingual cost (Phase 10)

* **H9.1** Semantically equivalent Telugu and Hindi inputs need more tokens than English with these tokenizers, which raises latency and memory per request. *Status:* Open. It needs human-verified parallel items.

## RQ10: Parameter-efficient fine-tuning (Phase 11)

* **RQ10** Within 4 GiB, what task gain and general-capability loss does QLoRA produce at different ranks and data sizes? *Status:* Open.

---

## Open questions (engineering, not hypotheses)

* **OQ-1** Source of the ~42 MiB non-parameter allocation after loading Qwen2.5-1.5B in INT8 (1.5 MiB for 0.5B).
* **OQ-2** Whether NVML's energy-counter granularity is adequate for sub-second trials. Validation: compare the counter with integrated power on long trials.
* **OQ-3** Provenance of `results/gpu_telemetry.csv` (13:02–13:06, 2026-11-27).
