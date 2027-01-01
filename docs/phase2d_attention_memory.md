# Phase 2D: why SDPA used more memory than eager attention

**Status:** diagnostic and exploratory (one probe session, 2026-12-19, recorded on battery power).
Memory values are allocator measurements and do not depend on the power state. Timings are
indicative only (n = 3–5 per point, on battery). Raw data:
`results/diagnostics/phase2d_attention_20261219T080254Z/` (`attention_probe.json`,
`attention_probe_extras.json`, the generated `report.md` and the figure). Code:
`src/llmlab/diagnostics/attention_probe.py` and `attention_report.py`.

Evidence labels: **[M]** directly measured; **[I]** inferred from measurements plus a stated
assumption; **[S]** suspected, consistent with the data but not isolated.

## Question

The legacy context benchmark, and the Phase 2 capacity run that reproduced it, found that
`attn_implementation="sdpa"` needed *more* extra memory than `"eager"` for Qwen2.5-0.5B FP16
(2217 vs 1915 MiB at 4096 prompt tokens). This is the opposite of the usual expectation for SDPA.

## Answer (short)

On this stack, Transformers' SDPA path does **not** run a fused attention kernel. It runs
PyTorch's **math** fallback **in FP32**, which materializes full L×L score and softmax matrices
at 4 bytes per element. Eager attention keeps the scores in FP16. A fused kernel (cuDNN) is
available, eligible and numerically equivalent. Restricting SDPA to it cut prefill extra memory
at L = 4096 from 2217 MiB to 191 MiB (−91%).

## Evidence chain

1. **[M] What Transformers passes.** Transformers 4.57.6 calls
   `F.scaled_dot_product_attention` for Qwen2 with `attn_mask=None`, `is_causal=True`
   (prefill), FP16 Q/K/V of shapes Q [1, 14, L, 64] and K/V [1, 2, L, 64], and
   **`enable_gqa=True`**. This held for all 24 layers in prefill and decode
   (call spy in `call_args`). In `integrations/sdpa_attention.py`, Transformers uses
   `enable_gqa` only when the mask is `None` on torch ≥ 2.5. Otherwise it expands K/V with `repeat_kv`.
2. **[M] Which kernels are eligible.** On torch 2.11.0+cu128 (Windows wheel):
   * FlashAttention: not usable. Torch warns *"Torch was not compiled with flash attention."*
   * Memory-efficient (CUTLASS) attention: not usable with GQA inputs. Torch warns *"For dense input,
     both fused kernels require query, key and value to have the same num_heads."*
   * cuDNN attention: usable (`can_use_cudnn_attention` returned True).
3. **[M] What the dispatcher picks.** The default SDPA priority order is
   FLASH → EFFICIENT → **MATH → CUDNN**. Because MATH comes before CUDNN,
   `torch._fused_sdp_choice` returns **MATH** for the exact call Transformers makes, in both
   prefill and decode. It returns EFFICIENT when K/V are repeated to 14 heads. Profiler kernel
   names agree: default SDPA in the model launches `ampere_sgemm_*` GEMMs and a
   `softmax<float,float,float>` kernel, and no fused attention kernel.
4. **[M] The math backend upcasts.** With the default
   `allow_fp16_bf16_reduction_math_sdp = False`, the math backend ran FP32 GEMMs and an FP32
   softmax. Setting the flag to True switched it to FP16 tensor-core GEMMs and cut peak extra
   memory from 2140 to 1173 MiB at L = 4096 (raw call), with time 120 → 58 ms.
5. **[M] Eager keeps scores in FP16.** Eager's kernels are FP16 GEMMs plus a
   `softmax<Half, float, float>`. That is FP16 scores with an FP32 softmax output, which Qwen2's
   eager code then casts back to FP16.
6. **[I] Why SDPA > eager.** Assuming the dominant temporaries are the per-layer L×L tensors (they
   scale as L², which the 1024/2048/4096 points follow: ×3.6 and ×3.8 per doubling for SDPA), SDPA-math
   holds two FP32 L×L tensors per head (scores and softmax: 2 × 4 B) while eager holds FP16 scores plus an
   FP32 softmax output and an FP16 copy (2 + 4 + 2 B). The theoretical ratio is 8/8 = 1.0 for these terms alone,
   so the remaining measured difference (+302 MiB at L = 4096) comes from extra math-path temporaries.
   See the residuals below.
7. **[M] Consistency with the capacity OOMs.** At L = 12288, the failed allocations were exactly one
   FP32 score matrix for SDPA (14 × 12288² × 4 B = 7.88 GiB) and one FP16 score matrix for eager
   (× 2 B = 3.94 GiB).

## Measured vs theoretical (model-level prefill, Qwen2.5-0.5B FP16, B = 1)

| L | eager MiB | SDPA default (math, FP32) MiB | SDPA cuDNN MiB | 2 FP32 L×L tensors × 14 heads, MiB (theory) | SDPA measured / theory |
|---|---|---|---|---|---|
| 1024 | 137.9 | 165.6 | 48.3 | 112 | 1.48 |
| 2048 | 502.0 | 589.0 | 95.5 | 448 | 1.31 |
| 4096 | 1915.0 | 2217.1 | 191.0 | 1792 | 1.24 |

For the raw SDPA call (no model), the measured/theory ratio for the FP32 math path is 1.13–1.19 and
for the FP16 math path 1.20–1.31. Theory counts scores, softmax, upcast Q/K/V copies, output and mask.
**The residual (about 300 MiB at L = 4096) is unexplained.** [S] Candidates are a materialized FP32
causal bias (L² × 4 B = 64 MiB) and a non-in-place masked or scaled copy of the scores. These have not
been isolated. Fused kernels (efficient, cuDNN) match an O(L) theory within 3% when no explicit mask is given.

## Numerical equivalence of the fused alternative

**[M]** Against eager attention (last-token logits; 32 greedy tokens) at L = 512, 2048 and 4096:

| L | SDPA-math max \|Δlogit\| | SDPA-cuDNN max \|Δlogit\| | greedy tokens equal (math / cuDNN) |
|---|---|---|---|
| 512 | 0.051 | 0.047 | 32/32 / 32/32 |
| 2048 | 0.041 | 0.041 | 32/32 / 32/32 |
| 4096 | 0.031 | 0.025 | 32/32 / 32/32 |

cuDNN deviates from eager no more than the default math path does. This is a short greedy check on
synthetic text, not a task-accuracy evaluation.

## Implications and what is not yet established

* **[M] Indicative speed.** At L = 4096, prefill took 6.0 s with default SDPA, 1.86 s with eager and
  0.66 s with cuDNN (on battery, median of 3). The default SDPA path is the slowest of the three for long prompts here. Anomaly: cuDNN prefill time barely changed from L = 2048 (651 ms) to L = 4096 (664 ms), although attention work grows about fourfold. This is unexplained and needs a repeat on AC power before any speed claim.
* **[I]** The cause is specific to this combination: a Windows PyTorch wheel without FlashAttention, GQA
  models, Transformers choosing `enable_gqa` when the mask is `None`, and MATH ranked before CUDNN. Linux
  wheels with FlashAttention, or non-GQA models, would likely not show it. This has not been tested here.
* **[I] Untested prediction.** Batches with padding (a mask is present) make Transformers use `repeat_kv`.
  The memory-efficient kernel then becomes eligible, so padded batches may use *less* attention memory
  than unpadded ones.
* **[S]** The decode step also dispatches to FP32 math (`_fused_sdp_choice` = MATH for q_len = 1). It
  is not known whether this contributes measurably to the per-token overhead studied in Phase 2B.
* New runner option: `load_configs: [{..., attn_implementation: sdpa, sdpa_backend: cudnn}]`. It
  sets the priority cuDNN → efficient → math around `generate`, via
  `torch.nn.attention.sdpa_kernel(..., set_priority=True)`. It is opt-in, so existing configs and trial keys are unchanged.
  Phase 2C uses it to measure how far the context ceiling moves.
