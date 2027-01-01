# Pre-execution check, 2026-12-19 (before any confirmatory observation)

Recorded before Phases 2B, 2C and 2E were executed. No protocol, hypothesis, exclusion rule or
analysis method was changed by this check.

## Environment (from `llmlab preflight`)

| Item | Value |
|---|---|
| Power | **AC connected** (battery 23%, charging) |
| Windows power plan | Balanced (381b4222-f694-41f0-9685-ff5bb260df2e) |
| Windows power mode (AC) | GUID ded574b5-45a0-4f42-8737-46345c09c238, commonly mapped to "best performance" (mapping unverified) |
| GPU | 40 °C, 0% utilization, 10.4 W, enforced power limit 58.9 W (it was 30 W on battery), no clock-event reasons |
| VRAM | 3,303.7 MiB free to PyTorch (4,096 MiB total) |
| System RAM | 2.65 GiB available of 15.68 GiB (83% used), swap 1.27 GiB |
| Disk | 24 GiB free on C: |
| Background CPU (3 s sample) | VS Code, Chrome, explorer, HP OMEN Command Center; no other GPU compute workload |
| Not readable | NVML current power limit (`NotSupported`); vendor performance profile (OMEN Command Center running, profile not inspected); display MUX state |

## Integrity

* `llmlab history verify`: all historical result files match their checksums.
* Test suite: 155 CPU tests pass (1 skipped: the opt-in GPU test). The GPU end-to-end test passes separately.
* `git diff` against the pre-registration commits (1cd1ea0 for 2B, c20a9f1 for 2C, 9b12e2c for 2E) is
  empty for every protocol, config and analysis file. No confirmatory run directory exists.
* A programmatic check of each config against its protocol (seeds, repetitions, factor levels,
  guards, group composition and order, blocked pairing in 2E) passed.

## Phase 2E statistical feasibility (re-checked)

Test as registered: two-sided sign-flip permutation test on paired log E2E, 20,000 Monte Carlo
resamples with +1 correction, n = 10 pairs per cell, Holm within each model family of m = 8 cells, α = 0.05.

| Quantity | Value |
|---|---|
| Exact minimum attainable p (all 10 pairs in one direction) | 2/2¹⁰ = 0.00195 |
| Monte Carlo p for such a sample (5 seeds) | 0.0016–0.0022 |
| Holm first-step threshold α/m | 0.00625 |
| Largest Holm-adjusted p if all 8 cells were extreme | 0.0172 (< 0.05) |

**Conclusion: n = 10 is sufficient. Every cell can reach significance after Holm correction. No
amendment is required.**

Power limitation, noted for interpretation and not as a change: the test uses the mean of the paired
differences. In the worst case of equal magnitudes, one pair in the opposite direction gives exact
p = 0.021, which fails Holm's first step. Cells with mixed directions may therefore be reported as
"no difference detected" even when the average effect is non-zero. That outcome is not evidence of
equivalence (protocol §5).

## Execution plan

Phases run one after another, one GPU process at a time, each in a fresh process:

1. 2B session s1 → (≥ 10 min idle, GPU ≤ 60 °C) → s2 → (same) → s3
2. 2B diagnostic profiling (§9)
3. 2C
4. 2E 0.5B FP16 → 2E 1.5B NF4

Before every step: AC power, GPU temperature, free disk and available RAM are checked and logged. If AC
is lost, the runner aborts the current step at the next trial boundary and records it. Completed
observations are kept, and the step is resumed later with `--resume`. Model downloads take place only after all timing work.
