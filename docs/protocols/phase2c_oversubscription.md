# Pre-registration: Phase 2C, context length and GPU memory oversubscription

| | |
|---|---|
| Status | **Pre-registered** (criteria fixed before data collection). Descriptive capacity study plus one prediction. |
| Registered | 2026-12-19 |
| Config | `configs/experiments/oversub_context_2c.yaml` |
| Prior evidence | `results/runs/20261219T072622Z_capacity_context_qwen25_05b_436485` (exploratory); Phase 2D diagnosis (`docs/phase2d_attention_memory.md`) |
| Driver setting | NVIDIA sysmem fallback **enabled** (driver default), unchanged by decision of 2026-12-19 |

## 1. Questions

For single-sequence greedy generation (32 output tokens) on the 4 GiB RTX 3050 Laptop, with
sysmem fallback enabled:

1. What are the maximum successful context, the maximum practical context and the
   oversubscription threshold for each configuration?
2. How do TTFT and decode speed degrade once allocations spill into shared system memory?
3. Does the attention path chosen in Phase 2D (default SDPA = FP32 math vs cuDNN SDPA) move those limits?

## 2. Conditions

| Group | Model | Weights | Attention |
|---|---|---|---|
| A | Qwen2.5-0.5B-Instruct | FP16 | SDPA, torch default dispatch (FP32 math path, per 2D) |
| B | Qwen2.5-0.5B-Instruct | FP16 | SDPA, cuDNN first (`sdpa_backend: cudnn`) |
| C | Qwen2.5-1.5B-Instruct | NF4 (FP16 compute) | SDPA, default |
| D | Qwen2.5-1.5B-Instruct | NF4 (FP16 compute) | SDPA, cuDNN first |

Prompt lengths: 256, 512, 1024, 2048, 3072, 4096, 5120, 6144, 8192 tokens (synthetic, B = 1).
3 repetitions per length. Capacity mode: lengths ascend, and a group stops at its first OOM or
timeout. The remaining trials are recorded as not run by design. Groups run in the order A, B, C, D.

## 3. Measurements per trial

* Directly measured: torch peak allocated and reserved memory; NVML device memory used;
  **Windows per-process dedicated and shared GPU usage** (PDH counters, sampled at 100 ms and read
  before and after each trial); system RAM used; process RSS; TTFT; every inter-token interval;
  TPOT; E2E; GPU temperature, clocks, power and clock-event reasons; status (success / oom / timeout / error / skipped_low_ram).
* **Direct spill** [M]: the process's Windows *Shared Usage* rises by more than 64 MiB during the trial.
* **Inferred spill** [I]: torch peak reserved > dedicated VRAM. This detects only spill large enough
  that reserved memory alone exceeds 4 GiB, so partial spill is missed.
  Both are reported. Direct spill is the primary signal.

## 4. Pre-defined criteria

For each group:

| Quantity | Definition |
|---|---|
| Maximum successful context | Largest L with ≥ 1 successful repetition, under any memory condition |
| Maximum practical context | Largest L such that it **and every smaller L** satisfy all of the following: 3/3 repetitions succeed; no direct spill and no inferred spill in any repetition; median TTFT ≤ 10 s; median TPOT ≤ 2 × the median TPOT at L = 256 |
| Oversubscription threshold (direct) | Smallest L where any repetition shows direct spill |
| Oversubscription threshold (inferred) | Smallest L where any repetition has reserved > dedicated |
| Latency degradation at spill | For the first spilled L: observed median TTFT divided by a prediction from a power-law fit (log TTFT on log L) to the non-spilled lengths ≥ 1024. Also TPOT relative to L = 256. Descriptive only. |

If a length beyond the threshold fails, the reason is reported (OOM, timeout or low RAM).

## 5. Prediction (from Phase 2D, stated before running)

**H-C1.** In groups B and D (cuDNN), the maximum practical context is 8192 (the largest tested)
and there is no direct spill at any length. In groups A and C (default SDPA), the direct
oversubscription threshold is ≤ 6144 and the maximum practical context is ≤ 5120.

Basis [I]: the FP32 math path holds two FP32 L×L score tensors per head per layer
(Qwen2.5-0.5B: 14 heads → about 2.7 GiB at L = 5120; Qwen2.5-1.5B: 12 heads → about 2.3 GiB). cuDNN needs O(L)
attention memory, and the KV cache is small (0.5B: 12 KiB per token; 1.5B: 28 KiB per token).

Decision: H-C1 holds if all four statements hold. Otherwise each failed statement is reported.
There is no inferential test, because capacity is a threshold measurement with 3 repetitions per point.

## 6. Safety limits

* `require_ac_power: true` (the run aborts and records it on battery).
* Trial timeout 180 s (decode is bounded with `max_time`; prefill cannot be interrupted, so a slow
  prefill is recorded as `timeout` when E2E > 180 s). A group stops at its first timeout.
* Cool-down before a trial if the GPU is ≥ 80 °C (wait until ≤ 70 °C, at most 300 s).
* The group stops (`skipped_low_ram`, recorded) if available system RAM falls below 1 GiB before a trial.
  This protects the machine from heavy paging while shared GPU memory is used.
* No other GPU work runs concurrently.

## 7. Exclusions and deviations

Nothing is excluded. Every trial is a capacity observation. Deviations are listed below with date and reason.

*None yet.*

---

## Appendix: separate protocol with sysmem fallback disabled (NOT executed)

This requires a manual change to an NVIDIA driver setting. It is **not** run without the user's
explicit approval, and the setting must be restored afterwards.

1. Record the current setting: NVIDIA Control Panel → Manage 3D settings → Program Settings →
   add `…\llm-engineering-lab\.venv\Scripts\python.exe` → *CUDA - Sysmem Fallback Policy*.
   Note the value (expected: *Driver Default*).
2. Set it to **Prefer No Sysmem Fallback** for that `python.exe` only and apply. Close and reopen the terminal.
3. Confirm: `uv run python -c "import torch; x=torch.empty(int(3.9*2**30), dtype=torch.uint8, device='cuda')"`
   should raise `torch.OutOfMemoryError` instead of succeeding.
4. Run the same config under a new name with the setting recorded:
   `uv run llmlab perf run --config configs/experiments/oversub_context_2c_nofallback.yaml --manual nvidia_sysmem_fallback_policy="prefer no sysmem fallback (python.exe)"`.
   The config is identical to `oversub_context_2c.yaml` except for `name`, `seed` and `manual_environment`.
5. Restore the setting from step 1 and confirm that step 3 succeeds again.

Expected [I]: each group's maximum successful context equals its oversubscription threshold minus one
length step, and failures become OOMs at the first length that would have spilled. The comparison
gives the cost of spill (time) against the cost of failure (no result) at each length.
