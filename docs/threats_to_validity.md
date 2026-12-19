# Threats to validity

The threats that apply to the platform's results, and what is done about each. Entries marked
*open* are not yet mitigated.

## Internal validity (is the measured effect caused by the manipulated factor?)

| Threat | Mitigation | Status |
|---|---|---|
| Order and drift effects (thermal build-up, background load, allocator state) | Randomized group and trial order; blocked pairs for paired factors; independent sessions; warm-ups for every condition | Implemented |
| Warm-up and cold-start effects | Cold probe and warm-ups recorded separately and excluded from statistics | Implemented |
| Thermal throttling | Cool-down guard before each trial; clock-event reasons per trial; pre-registered thermal sensitivity analysis | Implemented |
| Power state (battery cuts the power limit to 30 W) | AC captured per session; `require_ac_power` aborts and records; power-plan and power-mode GUIDs captured | Implemented |
| Hidden memory spill distorting latency | Direct per-trial spill measurement (Windows PDH) plus an inferred flag; spilled trials excluded from latency analyses and reported | Implemented |
| Output length varying between conditions | `min_new_tokens = max_new_tokens`; `output_length_ok` checked; violations excluded and reported | Implemented |
| Measurement-induced overhead (timing streamer sync, telemetry thread) | Streamer cost measured directly (P4); telemetry at 100 ms (PDH read about 0.24 ms) | P4 pre-registered, not run |
| Profiler perturbation | Profiling kept out of the throughput sessions | Implemented |
| Analysis flexibility (forking paths) | Hypotheses, thresholds, exclusions and analysis code committed before data | 2B, 2C and 2E done |
| Background processes on the laptop (browser using the GPU) | NVML compute-process count captured; manual `background_workload` field | Partly open: cannot be enforced |

## Construct validity (do the metrics measure what we say?)

| Threat | Notes |
|---|---|
| NVML GPU utilization ≠ SM occupancy | Never used as evidence of a CPU bottleneck. Kernel time from the profiler is used instead (P3). |
| Energy per token includes idle and baseline power and prefill | Reported as whole-window GPU energy, not net. Granularity at short trials is OQ-2 (exploratory energy CV was up to 0.37 at small batch). |
| TTFT includes the first token's device-to-host sync | The definition is stated; the streamer cost is measured. |
| Backend labels inferred from kernel names | Cross-checked with torch's own dispatcher (`_fused_sdp_choice`, a private API) and eligibility checks |
| Strict vs normalized answer extraction | Both are reported; the outcome taxonomy separates format failures from wrong answers |
| Partial IFEval checker | Not validated against the reference implementation; prompts with unsupported instructions are reported as unscorable |
| Generative HellaSwag differs from log-likelihood scoring | Labelled not comparable to leaderboards |

## External validity (how far do results generalize?)

* One GPU (RTX 3050 Laptop, 4 GiB, WDDM), one CPU and one OS. Results describe this platform. Laptop
  vendor firmware and fan profiles are not controllable.
* One software stack (PyTorch 2.11 Windows wheel without FlashAttention or Triton; Transformers 4.57.6
  `generate`). Phase 2D's mechanism depends on these versions.
* Small models (0.36–2 B parameters), mostly the Qwen2.5 family so far.
* Synthetic prompts for performance work: token content does not affect dense-model compute, but
  real-text length distributions are not represented.
* Greedy decoding only; vendor-recommended sampling (for example DeepSeek-R1) is not represented.

## Statistical conclusion validity

* Bonferroni or Holm control within pre-registered families; no correction across phases.
* Sample-size gates: percentiles and CIs are suppressed below minimum n (`llmlab.stats`).
* Sign-flip permutation tests have a minimum attainable p of 2/2ⁿ, which was checked when choosing n (2E).
* Session effects: the 2B bootstrap is session-stratified and requires sessions to agree in direction.
  Only 3 sessions exist, so between-session variance is estimated poorly.
* "No difference detected" is never reported as equivalence (no equivalence margins were pre-registered).

## Data and reproducibility

* Historical data: checksummed, never modified.
* Raw run data: append-only JSONL with checksums per run; derived outputs can be regenerated.
* Model revisions pinned by SHA; dataset revisions pinned by SHA (none downloaded yet).
* Open: OQ-3 (provenance of one historical telemetry file).
