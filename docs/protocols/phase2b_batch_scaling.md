# Pre-registration: Phase 2B, batch-size scaling of HF Transformers inference

| | |
|---|---|
| Status | **Pre-registered.** Committed before any confirmatory data was collected. |
| Registered | 2026-12-19 |
| Configs | `configs/experiments/confirm_batch_scaling_s{1,2,3}.yaml` |
| Analysis code | `src/llmlab/confirmatory/batch_scaling.py` (tested on synthetic data only: `tests/test_confirmatory_batch.py`) |
| Prior (exploratory) evidence | `results/runs/20261219T071927Z_explore_batch_scaling_qwen25_05b_926302` (0.5B FP16 only, 3 reps per batch, 1 session) |

## 1. Research question

On this hardware (RTX 3050 Laptop, 4 GiB, WDDM) and software stack
(PyTorch 2.11 + CUDA 12.8, Transformers 4.57.6 `generate`, bitsandbytes 0.50.2),
how does batch size affect (a) aggregate decode throughput, (b) per-sequence
time per output token and per-request latency, and (c) GPU energy per output token?

## 2. Status of prior evidence and what this test can claim

The thresholds below were chosen **after** seeing exploratory data for
Qwen2.5-0.5B FP16 (TPOT about 75 ms at every batch size from 1 to 32; energy per token
1.60 → 0.13 J). For that configuration, this study is a **replication** with new
sessions, a new trial order and 10× the repetitions. It is not an independent discovery. The
two NF4 configurations have no prior data, so for them the thresholds are a
priori predictions. The findings apply only to this machine, this
software stack, greedy decoding, 128 input tokens and 64 output tokens. They do not
generalize to other GPUs, engines (vLLM, llama.cpp) or sequence lengths.

## 3. Conditions

| Factor | Levels |
|---|---|
| Model × load configuration | Qwen2.5-0.5B-Instruct FP16 (`gpu-fp16-none-sdpa`); Qwen2.5-0.5B-Instruct NF4 (`gpu-fp16-nf4-sdpa`, FP16 compute); Qwen2.5-1.5B-Instruct NF4 (`gpu-fp16-nf4-sdpa`) |
| Batch size B | 1, 2, 4, 8, 16, 32 |
| Fixed | 128 input tokens per sequence (synthetic, identical lengths, no padding); exactly 64 output tokens (`min_new_tokens = max_new_tokens = 64`); greedy decoding; KV cache on; SDPA attention; pinned model revisions from `configs/models.yaml` |

Unit of observation: one `generate` call (one batch).

## 4. Hypotheses (primary family: 3 hypotheses × 3 configurations = 9 tests)

Every hypothesis is a threshold on the ratio R = mean(metric at B=32) / mean(metric at B=1),
tested separately for each configuration.

| ID | Metric | Prediction | Decision bound |
|---|---|---|---|
| H-B1 | Aggregate decode throughput, `decode_tokens_per_s` = B·(n−1)/(t_last − t_first) | R > 16 | lower CI bound > 16 |
| H-B2 | Per-sequence time per output token, `tpot_ms` = (t_last − t_first)/(n−1) | R < 1.25 | upper CI bound < 1.25 |
| H-B3 | GPU energy per output token, `gpu_energy_per_output_token_j` = NVML energy over [t0, t1] / (B·n) | R < 0.25 | upper CI bound < 0.25 |

Rationale: if each decode step's cost is dominated by work that does not
grow with batch size (weight reads, kernel launches, Python and framework overhead),
then TPOT stays nearly flat and throughput grows nearly in proportion to B. The
thresholds allow up to 2× sub-linearity (H-B1) and 25% per-sequence slowdown (H-B2).

**H-B4 (mechanistic, diagnostic, not part of the inferential family).** For
Qwen2.5-0.5B FP16 at B=1, the summed CUDA kernel time per decode step is less than
50% of the decode step wall time. It is tested by the profiling study in §9, not by the
throughput sessions. A positive result shows that the GPU is idle for most
of each step. It does **not** by itself identify which host-side component
(Python, framework dispatch, kernel launch, synchronization) causes the idling. §9
tests those separately.

**Secondary questions (descriptive, no multiplicity control, not hypothesis tests):**
TTFT, per-request latency (E2E), per-sequence and aggregate end-to-end throughput,
peak allocated and reserved memory, mean GPU utilization (NVML), mean CPU utilization,
temperature, clocks and power for each batch size; TPOT growth per batch doubling
(OLS slope of log2 TPOT on log2 B) for each configuration; whether NF4 and FP16 TPOT
scale differently with B. NVML GPU utilization is the fraction of time that *any*
kernel was running. It is not a measure of SM occupancy, and low values are **not**
treated as evidence of a CPU bottleneck.

## 5. Repetitions and justification

* 3 independent sessions. Each is a separate process that loads every model fresh, with its own
  trial order (seeds 2026121901–03). Sessions run sequentially with at least 10 minutes idle
  between them. The GPU must be at or below 60 °C at session start (read from the
  preflight record; if it is higher, wait).
* 10 measured repetitions per (configuration × B) per session, so n = 30 per cell
  and 540 measured trials in total.
* Justification: in the exploratory run, the CV of TPOT and decode throughput was
  0.02–0.065 per cell, and the CV of energy per token was 0.04–0.37 (largest at B ≤ 2,
  where the NVML energy counter covers few joules). With n = 30 per cell, the
  expected relative standard error of a ratio of means is ≤ 1.7% (throughput, TPOT) and
  ≤ 10% (energy at B = 1). The expected 99.44% CI half-widths are about ±5% and about ±28%.
  For 0.5B FP16, both are far from the decision bounds (exploratory R ≈ 32, 1.01 and 0.08).
  For the NF4 configurations, this precision can distinguish the thresholds
  unless the true ratio lies within about 5% (H-B1, H-B2) or about 28% (H-B3) of them.
  Multiple sessions are required because between-session variation (thermal state,
  background load, driver state) is expected to exceed within-session variation.
  Three sessions are the minimum that can show inconsistency in the direction of an effect.

## 6. Procedure (per session)

1. Preflight: a session-level environment capture (`llmlab.preflight`). The session aborts and
   the abort is recorded if the machine is not on AC power (`require_ac_power: true`). The NVIDIA
   sysmem-fallback policy is recorded manually as "driver default (enabled)".
2. Group order (the three configurations) is randomized per session.
3. Per group: a group-level preflight (revision, quantization, attention and memory
   estimate) → load → 1 cold-start probe (recorded and not analysed) → 2 warm-ups at
   B = 1 → 1 warm-up for every B in random order → 60 measured trials in random order.
4. Before each trial: if the GPU is ≥ 80 °C, wait until it reaches ≤ 70 °C (at most 300 s). The wait
   is recorded in the trial.
5. Each trial records TTFT, every inter-token interval, TPOT, decode and E2E
   throughput, per-request latency, peak allocated and reserved memory, NVML telemetry at
   100 ms (utilization, temperature, clocks, power, clock-event reasons), the NVML energy
   counter delta, CPU utilization, RSS, and Windows per-process dedicated and shared GPU memory
   (direct spill measurement).
6. No other GPU-heavy or CPU-heavy work runs on the machine during a session.

## 7. Failure handling, exclusions and stopping

* Every outcome is recorded: `success`, `oom`, `timeout` (120 s), `error` and
  `skipped_preflight`. Nothing is deleted.
* **Exclusions from analysis (decided in advance and listed in the report):** non-success
  status; generated length ≠ 64; direct spill (Windows shared usage rose by more than 64 MiB);
  inferred spill (reserved > dedicated VRAM). **No outlier removal.**
* **Sensitivity analysis:** the primary ratios are recomputed after removing trials whose
  telemetry window contains a thermal clock-event reason. The primary decision does not
  change. The sensitivity result is reported next to it.
* **Stopping:** fixed n. No optional stopping. No sessions are added or removed
  based on results. A session that aborts (battery, 3 consecutive errors) is resumed
  with `--resume`. If it cannot be completed, it is analysed as it stands and the
  shortfall is reported. The decision then carries a "[only k of 3 sessions]" tag.
* A configuration that fails to load in every session is reported as "not tested".

## 8. Statistical analysis

* Estimate: the ratio of pooled means at B = 32 and B = 1, for each configuration and hypothesis.
* Interval: session-stratified percentile bootstrap (resampling within each session;
  20,000 resamples; seed 20261219) at the Bonferroni-adjusted level 1 − 0.05/9 = 99.44%
  (two-sided).
* Decision: **supported** if the relevant CI bound clears the threshold **and** all
  three session-level ratios are on the predicted side. **Not supported** if the CI lies
  entirely on the wrong side. Otherwise **inconclusive**, with the reason stated.
* Effect size: Hedges' g (B = 32 vs B = 1, pooled over sessions) is reported next to the
  ratio. The ratio is the primary effect size.
* Descriptive curves: the mean and 95% bootstrap CI of every metric at every B.

## 9. Diagnostic profiling study (after the sessions; never mixed into the sessions)

Because profilers perturb timing, these runs are separate and are not used for
latency estimates. Script: `src/llmlab/diagnostics/decode_profile.py`.

| ID | Measurement | Purpose |
|---|---|---|
| P1 | Device-to-device copy bandwidth (256 MiB, 50 reps) | Lower bound for a decode step: weight bytes read per step / measured bandwidth |
| P2 | Launch cost: 10,000 tiny kernels issued eagerly vs replayed from a CUDA graph | Host launch cost per kernel vs GPU-side cost |
| P3 | `torch.profiler` over `generate` (32 new tokens; B = 1, 8, 32; 0.5B FP16 and NF4) | Kernel time per decode step, kernel count per step, CPU op time, step wall time → H-B4 |
| P4 | `generate` with and without the timing streamer (10 alternating pairs) | Cost of the streamer's per-token device-to-host copy |

Every mechanism statement in the findings is labelled as measured
(directly observed), inferred (follows from the measurements plus an explicit
assumption) or suspected (consistent with the data but not isolated).

## 10. Deviations

Any change to this protocol, the configs or the analysis code after this commit is
listed here with its date and reason. The original text stays in git history.

**D1 (2026-12-19, after all three sessions were collected; before any registered analysis
output existed): data-loading bug fix.** The registered analysis code read the experiment name from a
top-level `name` key in `manifest.json`. The perf runner stores it under `config.name`. Session discovery
therefore found no runs (`No confirmatory session runs found.`). The fix adds `run_name()`, which reads
`config.name` and falls back to `name`, and uses it for both discovery and session labels. Only the
lookup changed: hypotheses, thresholds, exclusions, the bootstrap and the decision rules did not. A
regression test with the real manifest layout was added. Before this fix, the only use of the 2B data had
been the exploratory session-duration diagnostic, which does not use this code.
