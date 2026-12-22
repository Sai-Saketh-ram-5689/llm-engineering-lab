# Phase 2D-F: attention backend study on AC power (pre-registration)

Status: **pre-registered, not yet executed.** This document was written and committed
before any data for this study were collected. The exploratory Phase 2D results
(`results/diagnostics/phase2d_attention_20261219T080254Z/`, recorded on battery power) stay
unchanged as exploratory evidence. They motivated this study but are not part of its analysis.

Code: `src/llmlab/confirmatory/attention_backends.py` (timing, memory, profiling, attribution)
and `src/llmlab/confirmatory/attention_numerics.py` (numerical agreement and downstream accuracy).

## 1. Questions

1. On AC power, how do the four attention paths compare in prefill memory and time between
   512 and 4096 tokens? The paths are eager, SDPA default dispatch, explicit SDPA math and SDPA cuDNN.
2. **Residual memory (open finding 1).** The default (math) path uses about 300 MiB more at
   L = 4096 than two FP32 L×L tensors per head. What are those extra allocations?
3. **Flat cuDNN timing (open finding 2).** On battery, cuDNN prefill took 651 ms at L = 2048 and
   664 ms at L = 4096. Does this replicate on AC power? If it does, which kernels did not scale?
4. Does cuDNN change the model's outputs? This question is answered with metrics beyond 32 greedy tokens:
   teacher-forced logit, top-k and distribution differences, longer greedy generations on natural
   text, and paired downstream accuracy.

## 2. Fixed design

| Item | Value |
|---|---|
| Model | `qwen2.5-0.5b-instruct`, FP16, revision pinned in `configs/models.yaml` |
| Workload (timing, memory) | B = 1 prefill, `model(input_ids, attention_mask, use_cache=True, logits_to_keep=1)`, synthetic token ids from `llmlab.workloads.synthetic_batch` (as in exploratory 2D) |
| Confirmatory arms | A1 `eager`; A2 `sdpa_default` (no backend context); A3 `sdpa_math` (`sdpa_kernel([MATH])`, torch default `allow_fp16_bf16_reduction_math_sdp=False`); A4 `sdpa_cudnn` (`sdpa_kernel([CUDNN_ATTENTION])`, strict: no fallback) |
| Exploratory arm | E1 `sdpa_math_reduced`: MATH with `allow_fp16_bf16_reduction_math_sdp(True)` |
| Core lengths | L ∈ {512, 1024, 2048, 3072, 4096}, all arms |
| Extended lengths | L ∈ {6144, 8192, 12288, 16384}, A4 cuDNN only, exploratory, under the safety gate in §5 |
| Block design | Model loads in ABBA order by attention implementation: either [eager, sdpa, sdpa, eager] or [sdpa, eager, eager, sdpa], chosen by `SEED_DESIGN = 2026121941`. Each block is a fresh model load in the same process. |
| Within a block | For each L in a seeded random order: a **cold call** for each arm (first call at that shape in the block, timed separately), then 3 warm-up calls per arm, then **5 rounds**. Each round times one call per arm, with arm order shuffled per round. |
| Replication | 2 blocks per implementation × 5 rounds = **10 timed calls per (arm, L)** |
| Timing | CUDA events around the forward call, after `torch.cuda.synchronize()`. Wall-clock `perf_counter` is recorded alongside. |
| Memory | A separate, untimed call per (arm, L, block): peak allocated above the post-load baseline (`max_memory_allocated`) and peak reserved |
| Telemetry | `TelemetrySampler` at 100 ms (the perf runner's interval) for the whole block. Per call: GPU clock, power, temperature, throttle reasons and Windows PDH `Shared Usage` (direct spill measure) |
| Kernel profiling | After all timing blocks: one `torch.profiler` call per (arm, L), with CUDA kernel time grouped into categories (attention core, GEMM, softmax, elementwise/other) and the top 15 kernels |
| Memory attribution | After profiling: one call per (arm, L ∈ {2048, 4096}) under `torch.cuda.memory._record_memory_history`. The allocator trace is replayed to recover the set of live blocks at the peak, labelled by size class and allocating frame |

Numerical agreement and downstream accuracy run in a separate command after the timing study (§6).

## 3. Hypotheses (confirmatory)

The family has 6 stochastic tests: H-D2 (3 lengths), H-D3 (1) and H-D5 (2 tasks). Bonferroni gives
α_B = 0.05 / 6 = 0.00833. Two-sided intervals use the 99.17% level. Equivalence intervals use the
1 − 2α_B = 98.33% level (TOST at α_B). Bootstrap: 20,000 resamples, seed 2026121944, stratified by block.

| ID | Statement | Measure | Decision rule |
|---|---|---|---|
| H-D1 (deterministic) | cuDNN needs at most 15% of the default path's extra prefill memory at L = 4096 | peak extra MiB, A4 / A2, per block | **Supported** if the ratio ≤ 0.15 in every block. **Not supported** if it is > 0.15 in any block. |
| H-D2 (3 tests) | cuDNN prefill is faster than default SDPA at L = 2048, 3072 and 4096 | ratio of mean CUDA-event time, A4 / A2, per L | **Supported** at that L if the CI upper bound < 1.0. **Contradicted** if the CI lower bound > 1.0. Otherwise **inconclusive**. |
| H-D3 (1 test) | The battery anomaly does not replicate: cuDNN prefill time grows substantially from 2048 to 4096 tokens | ratio of mean time, A4 at L = 4096 / A4 at L = 2048 | **Supported** (anomaly not replicated) if the CI lower bound > 1.5. **Anomaly replicated** if the CI upper bound < 1.2. Otherwise **inconclusive**. |
| H-D4 (deterministic, manipulation check) | The default path dispatches to the math backend on AC power, as it did on battery | observed backend class and peak extra memory, A2 vs A3 | **Supported** if the kernel classification matches and peak memory differs by ≤ 2% at every core L. |
| H-D5 (2 tests) | cuDNN does not change downstream accuracy by more than 3 percentage points relative to eager | paired accuracy difference, A4 − A1, on ARC-Easy-val and BoolQ-long (§6) | **Equivalent** if the 98.33% CI lies within [−3, +3] pp. **Different** if the 99.17% CI excludes 0. Otherwise **not established**. |

Rationale for the numbers:
* H-D1: the battery ratio was 191 / 2217 = 0.086. A threshold of 0.15 leaves room for AC-specific variance and is still a large effect.
* H-D3: attention FLOPs grow fourfold and linear-layer FLOPs twofold from 2048 to 4096. A ratio below 1.5 would mean large non-scaling overheads.
* H-D5: a 3 pp margin is below typical between-model differences on these tasks for small models.

## 4. Secondary and descriptive analyses (no decision rules)

* All other arm pairs and lengths, including eager vs cuDNN, cold-call times and the extended cuDNN lengths.
* E1 `sdpa_math_reduced` memory and time.
* **O1 (residual memory).** Replay the allocator trace for A2 and A3 at L = 4096 and list the live
  blocks at the peak by size. Each size is matched against named candidates, for example
  `14·L²·4 B` (FP32 scores per head), `L²·4 B` (FP32 mask or bias), `L²·1 B` (bool mask) and FP32
  copies of Q, K, V or the output. The finding is *explained* if the named candidates cover ≥ 90%
  of peak extra bytes. Otherwise it is reported as partially explained, with the unexplained remainder.
* **O2 (scaling).** Profiler kernel time by category at L = 2048 and 4096 for A4. If H-D3 is not
  supported, this identifies the categories that did not scale. GPU clocks per call (telemetry) test
  whether clock changes, not work, explain any flatness.
* Thermal sensitivity: H-D2 and H-D3 recomputed after excluding calls whose telemetry window shows
  a thermal throttle reason.

## 5. Safety, exclusions and stopping

* **AC power is required** at the start of each block and is checked before every round. If AC power
  is lost, the study stops after the current call. Completed observations are kept, and the session
  is marked incomplete. Confirmatory analyses need all four blocks to be complete.
* **Thermal.** A block starts only at GPU ≤ 60 °C. Before each round, if the GPU is > 80 °C, wait until
  it is ≤ 70 °C (maximum 10 minutes) and record the event.
* **Memory safety gate.** No arm runs beyond L = 4096 except A4. For each extended length, A4 runs only if
  `extra(4096) × (L / 4096) × 1.5 + 256 MiB` ≤ the free device memory after loading (`mem_get_info`). The
  ladder stops at the first OOM, error or spill.
* **Spill.** A call counts as *spilled* if the PDH process `Shared Usage` maximum within the call exceeds
  the block baseline by more than 64 MiB. Spilled calls are excluded from timing hypotheses and reported.
  If more than half of the calls in a confirmatory cell spilled, the hypotheses using that cell are
  *not evaluable*.
* **Failures** (OOM, error) are recorded with their status and message. They are never dropped.
* Nothing else runs on the GPU during this study, and no downloads take place.

## 6. Numerical agreement and downstream accuracy

Run by `python -m llmlab.confirmatory.attention_numerics collect`, after the timing study.

**Data.** These are pinned revisions from `configs/datasets.yaml`. Accuracy values here are **not benchmark
claims**. They serve only as paired comparisons between backends. To keep this study separate from
the Phase 3 evaluation samples, it uses only the BoolQ **train** split and the ARC-Easy **validation**
split. Phase 3 uses BoolQ validation and ARC-Easy test.

* **Natural-text documents.** BoolQ-train passages are shuffled (seed 2026121942) and concatenated
  until a document reaches L tokens, then truncated to exactly L. For teacher-forced metrics there are
  8 documents for each L ∈ {512, 2048, 4096}. For greedy generation there are 16 different documents
  for each L ∈ {512, 2048, 4096}.
* **ARC-Easy-val.** All 570 validation items, with the prompt from `llmlab.evals.registry.adapt_arc` and the chat template.
* **BoolQ-long.** 300 BoolQ-train items, sampled with seed 2026121943 from items whose passages are not used
  as documents above. Each prompt is built as follows:
  * unrelated BoolQ-train passages form a preamble headed "Unrelated documents:";
  * the target passage and question follow, in the format of `adapt_boolq`;
  * the preamble is trimmed by tokens so that the full chat prompt is 3072 ± 16 tokens.

**Arms.**
* Teacher-forced metrics: A1–A4 and E1.
* Greedy generation and downstream accuracy: A1, A2 and A4.
* Secondary reference: an FP32 eager model, used for teacher-forced metrics at L ≤ 2048 only.

**Metrics.**
* *Teacher-forced (per position, all L positions).* Logits are computed in FP32 from each arm's
  final normed hidden states, using the same LM-head weights. Against the A1 eager reference, the
  metrics are:
  * max |Δlogit| over the vocabulary;
  * KL(ref ‖ arm);
  * total variation distance;
  * top-1 agreement;
  * top-5 set equality.
  Results are summarized per (arm, L) as the mean, median, 99th percentile and max over positions and documents.
* *Greedy generation.* 128 new tokens, with `do_sample=False` and `min_new_tokens=128`. Metrics are the
  fraction of prompts identical to eager across all 128 tokens and the distribution of the first
  divergence index. Tokens after the first divergence are not compared.
* *Downstream.* One forward pass per item. The prediction is the argmax of the next-token logits
  restricted to the answer tokens:
  * ARC: the option letters.
  * BoolQ: {yes, Yes} vs {no, No}, using the maximum within each group.

  The study also reports whether the unrestricted argmax is an answer token (a format-validity check),
  accuracy with a Wilson 95% CI, the paired difference with its CI, the discordant counts and an exact McNemar test.

The paired difference CI uses a percentile bootstrap over items, with 20,000 resamples and seed 2026121944.

## 7. What would change the conclusions

* If H-D4 fails, the default path is no longer math on this machine (for example, after a driver or
  torch change). The exploratory mechanism would then not apply, and A2 would be reported as its observed backend.
* If cuDNN is not eligible at some length (the strict context raises an error), that cell is recorded
  as an error. H-D1 to H-D3 are then not evaluable at that length.

## 8. Amendments, execution order and deviations

**A1 (2026-12-19, before any data were collected): sample-pool isolation.** A project-wide rule
(`llmlab.evals.pools`) now requires four non-overlapping pools: dev, pilot, confirmatory model evaluation
and this study's `attention_backend` pool. The section 6 data rules are amended as follows:
* BoolQ-train rows are not used if their passage also appears in the BoolQ dev, pilot or confirmatory pools
  (BoolQ validation). This applies to documents, BoolQ-long targets and distractors.
* Rows whose normalized content fingerprint occurs in any evaluation pool are not used. For ARC-Easy-val, any
  such duplicates of ARC-Easy test items are dropped from the "all 570 items".
* The numbers excluded are recorded in `results/evals/samples/attention_backend.json`. That file freezes
  every row the study uses, with seeds, dataset revisions and file SHA-256.

Hypotheses, metrics, margins and the analysis are unchanged.

**A2 (2026-12-19, before any data were collected): host-CPU placement probe (measurement only).**
The Phase 2B sessions showed an episodic slow host regime, with these features:
* TPOT was about 2×;
* the GPU waited at low clocks, and `gpu_idle` was the only throttle reason;
* total CPU utilization did not rise, and the regime was not thermal;
* it was more frequent when the machine was otherwise idle.

See `results/confirmatory/phase2b_batch_scaling/diagnostics/`. Every timed call now also records:
* the logical CPU of the launching thread before and after the call, with its Windows efficiency class
  (`llmlab.hostcpu`, read-only);
* per-core utilization during the call;
* at session start, the process power-throttling state.

Nothing is changed or set. The analysis adds an **exploratory** placement summary per arm and an
exploratory H-D2 sensitivity analysis restricted to calls known to run on a performance core. The
confirmatory decisions use all non-spilled calls, as registered. The within-round interleaving of the SDPA
arms (section 2) already exposes those arms to the same host regime. Eager-vs-SDPA contrasts span separate
blocks and are more exposed, so they remain secondary.

**Execution order (as planned, recorded for clarity).** The steps run in this order:
1. Timing, memory, profiling and attribution (`attention_backends collect`), after the Phase 2B, 2C and 2E
   sequence has finished.
2. Numerical comparisons and ARC-Easy and BoolQ downstream accuracy (`attention_numerics collect`), only
   after both datasets have been fetched at their pinned revisions.

The study needs both parts complete before H-D5 is evaluated. Any further change to this order will be
recorded here.

**Deviations.** None so far. Any deviation will be listed here with its date and reason before the
analysis is run.

**A3 (2026-12-22, after the first full timing collection; analysis not yet run): process supervision.** The first full run (`20261221T191750Z`) wrote all observations and `session_end: complete`, then the process died with a native access violation at exit. Collection is now launched through `llmlab.confirmatory.guarded_collect`, which judges completion from `raw.jsonl`, records exit codes, and resumes a mid-study native crash with `--resume` (at most one resume, only after progress). No condition, order, sample size, hypothesis or analysis rule changed. The run `20261221T191750Z` is accepted as the registered timing collection. See `docs/integrity/2026-12-22_phase2d_exit_crash.md`.

