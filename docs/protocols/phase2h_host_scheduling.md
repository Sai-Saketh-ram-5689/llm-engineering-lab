# Phase 2H: host-side scheduling and GPU inference (pre-registered diagnostic)

Status: **pre-registered, not executed.** Runs only after the registered experiments (2B, 2C, 2E and
2D-F) are complete. Code: `src/llmlab/diagnostics/host_scheduling.py`, `src/llmlab/hostcpu.py` and
`src/llmlab/winpdh_cpu.py`.

## 1. Motivation and scope

In the three Phase 2B sessions, 182 of 540 measured trials (34%) ran in a slow regime. This used an
ad hoc label: TPOT more than 1.5× the cell's 20th percentile. Observed in the slow regime:
* TPOT about 2× normal;
* GPU graphics clock 400–1200 MHz, with `gpu_idle` as the only throttle reason;
* lower GPU temperature and power, and no rise in total CPU utilization;
* slow trials cluster in time;
* slow trials were *less* often near agent activity (13% vs 51% within ±15 s).

See `results/confirmatory/phase2b_batch_scaling/diagnostics/`. Those 2B observations are exploratory.
Slow trials remain in every registered analysis and are never labelled invalid. This study is an
independent exploratory question: **are slowdown episodes associated with specific hardware or
scheduling conditions?** It reports associations, not established causes.

**What is never changed** (any change needs approval and a new protocol): CPU affinity, process or thread
priority, power plans, power-throttling (EcoQoS) settings, OS or NVIDIA settings. The only manipulated
factors are:
* this lab's own instrumentation level;
* a light companion process started by this study, which runs 50 ms of busy work every 2 s.

## 2. Step 0: heterogeneous cores and monitoring reliability (`calibrate`)

* **Heterogeneity.** Read each logical processor's efficiency class from `GetSystemCpuSetInformation`.
  The pre-check on 2026-12-19 gave classes `[1]*8 + [0]*4`, consistent with the i5-12450H: 4 P-cores
  with 2 threads each, and 4 E-cores.
* **Placement probe.** `GetCurrentProcessorNumber` read immediately before and after 20 ms busy windows.
* **Workload.** k ∈ {1, 2, 4, 8, 12} concurrent busy-loop processes, 20 s per phase. The scheduler places
  them; no affinity is set. Per-core effective frequency (PDH) is sampled mid-phase as a cross-check.
* **Reliability rule.** The placement measure is declared *reliable* only if all of these hold:
  * the CPU is heterogeneous;
  * at least 80% of windows start and end on the same logical processor;
  * in at least one phase with at least 30 stable windows per class, the 95% bootstrap CIs of the median
    loop rate on P and E logical processors do not overlap, and the P/E ratio is at least 1.15.

  If the rule fails, the placement variables (E-core fraction, migrations) are reported descriptively only.

## 3. Monitoring design (`monitor`)

| Item | Value |
|---|---|
| Workload | Qwen2.5-0.5B-Instruct FP16 SDPA, B = 1, 128 synthetic prompt tokens, 64 greedy new tokens (`min_new_tokens = 64`); the regime was strongest in this configuration in 2B |
| Factors | instrumentation ∈ {minimal, full} × companion ∈ {off, on} |
| Blocks | 4-minute blocks; 4 rounds, each a seeded permutation (seed 2026121961 + round) of the 4 conditions; 64 minutes |
| Minimal instrumentation | per trial: wall time and processor number at start and end |
| Full instrumentation | adds a per-decode-step hook, NVML at 200 ms and a host sampler at 200 ms (listed below); every 10th trial in a full block runs under `torch.profiler` and is **analysed separately** |
| Host sampler (full only) | PDH effective MHz, utility and time per logical CPU; seconds since the last user input; the foreground process; the top 8 CPU-consuming processes every 5 s |
| Safety | GPU > 80 °C pauses (until ≤ 70 °C, at most 10 min; the block keeps its measuring time); AC power is checked per block; every event is logged |
| Agent behaviour | While the monitor runs, the agent issues no other tool calls apart from a sleep-based wait for completion. The agent's activity is checked afterwards from the session transcript timestamps |

Every record carries a monotonic sequence and a wall time, so the temporal order is preserved.

The full instrumentation answers the questions as follows:

| Question | Measured by |
|---|---|
| P- vs E-core execution | processor number and efficiency class at each decode step |
| Thread migration | changes of processor number between steps |
| Per-core utilization and effective frequency | PDH sampler |
| GPU idle intervals and kernel launch intervals | profiled trials: gaps between kernel intervals, CPU-side `cudaLaunchKernel` spacing |
| Python overhead | profiled trials: step time not spent in kernels; full blocks: step-time distribution |
| Synchronization overhead | profiled trials: time in `*Synchronize` calls |
| Windows background scheduling | foreground process, top processes, user idle time |
| Instrumentation overhead | minimal vs full contrast |

## 4. Analysis (pre-specified; all exploratory)

Outcomes:
* the primary outcome is log per-token time from `e2e_ms / 64`, which is available in both instrumentation levels;
* in full blocks, log TPOT from the step timestamps.

1. **Instrumentation overhead.** Difference of mean log per-token time, full minus minimal, with a
   cluster (block) bootstrap of 10,000 resamples. Full instrumentation is deemed acceptable if the upper
   95% bound of the ratio is below 1.02.
2. **Companion effect.** Same estimator, on − off.
3. **Associations (full blocks, unprofiled trials).** OLS of log TPOT on four predictors:
   * E-core step fraction;
   * migrations per step;
   * user idle > 60 s;
   * companion on.

   Newey–West HAC standard errors use lag 10 trials, so serial correlation is accounted for. Effects are
   reported as % change in TPOT with a 95% CI. Placement coefficients are interpreted only if step 0 is reliable.
4. **Clustering (supplementary).**
   * Slow-trial label: TPOT more than 1.5× the condition's 20th percentile. It is used only for these descriptions.
   * Wald–Wolfowitz runs test, episode-length distribution, and 2-state transition probabilities.
   * For E-core fraction, migrations and user idle: the difference between slow and normal trials, with a block bootstrap.
5. **Profiled trials.** GPU busy fraction, idle-gap and launch-interval distributions, and synchronization time,
   compared descriptively between slow and normal profiled trials.
6. **Phase 2B supplementary** (`supplementary-2b`). Run on the existing 2B data:
   * per-session runs tests and episode lengths;
   * a moving-block bootstrap (blocks of 10 consecutive trials within a session) of the H-B ratios, as a
     sensitivity check against serial dependence.

   The registered 2B decisions are unchanged and keep all trials.

## 5. Interpretation limits

* These are observational associations on one laptop, one OS build and one driver. Nothing is generalized beyond them.
* The processor number is a point sample. A thread can migrate between samples. The step-level sampling
  limits this risk but cannot rule it out.
* `% Processor Performance` reflects Windows' estimate of delivered frequency.
* The companion contrast is an intervention on this lab's own workload only. A difference is
  consistent with an idle-related power or scheduling state, but it does not identify the mechanism.
* A test that changes affinity, priority or EcoQoS opt-out would establish causation. It needs approval
  and a separate protocol.

## 6. Deviations

**D1 (2026-12-19, made after the first `supplementary-2b` output was seen).** This changes the
supplementary 2B analysis only.
* **What went wrong.** As committed in `4d7aa48`, the code computed the slow label's 20th percentile
  within each session. The reference label in section 1 (182/540) pools each (model, config, batch)
  cell over the three sessions. With within-session cells, a session that runs slow throughout is
  measured against its own slow P20, so most of its slow trials are not flagged: 46 within-session
  vs 182 pooled.
* **What changed.** Both labels are now reported (`sessions` and `sessions_pooled_cells`). The pooled
  label is the one consistent with section 1. The moving-block bootstrap also reports the registered
  Bonferroni level (99.44%) next to the 95% interval, so it can be compared with the registered decisions.
* **What did not change.** The first output's within-session numbers are unchanged. No trial is excluded.
  The registered 2B decisions are unchanged.

**D2 (2026-12-23, before any complete monitoring session was analysed).** The first monitoring session (`20261222T012729Z`) was killed in block 5 of 16 (power source change, then standby) and is excluded. The monitor is restarted from the beginning in a new session directory with the step-0 calibration reused unchanged (it is `reliable: false`; coefficients for placement are therefore not interpreted). A session is accepted only if the whole design is present (`monitor_completeness`); `session_end` alone does not count. No condition, seed, block length, hypothesis or analysis rule changed. See `docs/integrity/2026-12-23_phase2h_interrupted_session.md`.

**D3 (2026-12-23, before any registered 2H analysis).** Monitoring session `20261223T175208Z` ran while the agent was preparing the overnight automation (tool calls between about 17:53Z and 18:20Z), which section 5 forbids. That session is annotated as exploratory and excluded from the registered analysis; a clean session is run from a detached process with no agent active, reusing the step-0 calibration unchanged. No hypothesis, condition, seed, block length or analysis rule changed. See `docs/integrity/2026-12-23_phase2h_agent_activity.md`.

