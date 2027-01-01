# Hardware and Software Constraints

All values below were measured on 2026-12-19 with `uv run llmlab env` unless stated otherwise. Re-run that command before any experiment. Every run manifest also captures the snapshot automatically.

## 1. Platform

| Component | Value |
|---|---|
| GPU | NVIDIA GeForce RTX 3050 Laptop GPU, compute capability 8.6, 16 SMs |
| VRAM | 4,095.5 MiB total. **3,305.7 MiB free to PyTorch** after CUDA context creation (idle desktop) |
| Driver / CUDA | 610.91 / CUDA 12.8 (PyTorch wheel `2.11.0+cu128`), cuDNN 9.19 |
| CPU | Intel Core i5-12450H: 8 cores (4P + 4E), 12 threads |
| RAM | 15.68 GiB total. **Typically 1.9–2.7 GiB available** during the audit session (other applications open) |
| Disk | 16.8–19.0 GiB free on C: (fluctuated during the session, probably pagefile growth) |
| OS | Windows 11 Home (10.0.26300), PowerShell 5.1 |
| Python | 3.12.12 via uv 0.10.6 |
| Power | Laptop on AC during experiments. NVML does not expose a power limit (`power.limit = N/A`) |

## 2. Precision and kernel support

| Feature | Status on this machine | Consequence |
|---|---|---|
| FP16 | Supported | Default compute dtype for historical comparability |
| BF16 | Supported (`torch.cuda.is_bf16_supported() = True`, Ampere) | Preferred for BF16-trained models with FP16 overflow risk (e.g. Gemma 3) |
| FP8 | **Not supported** (needs CC ≥ 8.9) | FP8 quantization is out of scope |
| bitsandbytes INT8 / NF4 / NF4-DQ | Working (0.50.2, measured historically and in the framework) | LLM.int8 is slow (6.2 tok/s historical vs 21.0 FP16) |
| SDPA attention | Working | Historical long-context memory suggests a non-flash path (hypothesis H2.3) |
| FlashAttention-2 package | Not installed | No `flash_attention_2` backend |
| Triton | **Not available** (warning at `import torch`) | `torch.compile` GPU (Inductor) and CUDA-graph decode paths unavailable without `triton-windows` |
| vLLM | Not supported natively on Windows | Phase 13 needs WSL2 or Linux, so it is likely excluded |
| NVML energy counter | **Supported** (`nvmlDeviceGetTotalEnergyConsumption`) | Energy per token is measured directly, not estimated |

## 3. Memory budget

Weight estimates come from `llmlab models list`. That estimator was validated against historical allocations to within about 1% (see repository_audit.md §3.4). Usable VRAM is about 3,300 MiB, not 4,096.

| Model | Params | FP16 weights (MiB) | NF4 weights (MiB) | Feasibility (GPU-only, short context) |
|---|---:|---:|---:|---|
| SmolLM2-135M | 0.13B | 257 | 111 | Comfortable, including CPU-only |
| SmolLM2-360M | 0.36B | 690 | 259 | Comfortable |
| Qwen2.5-0.5B (cached) | 0.49B | 942 | 452 | Comfortable. Measured up to 4,096 input tokens (FP16) |
| Qwen3-0.6B | 0.75B | 1,434 | 616 | FP16 likely fits |
| TinyLlama-1.1B | 1.10B | 2,098 | 770 | FP16 likely fits. Context limit 2,048 |
| Qwen2.5-1.5B (cached) | 1.54B | 2,944 | 1,148 | FP16 marginal: planner says "exceeds" with its activation allowance. **Never attempted historically.** NF4 measured OK |
| SmolLM2-1.7B | 1.71B | 3,264 | 1,056 | FP16 very unlikely. NF4 OK |
| DeepSeek-R1-Distill-Qwen-1.5B | 1.78B | 3,390 | 1,593 | FP16 no. NF4 OK (untied 152k-vocab head stays FP16) |
| Qwen3-1.7B | 2.03B | 3,875 | 1,516 | FP16 no. NF4 OK |
| Granite-3.3-2B | 2.53B | 4,832 | 1,497 | NF4 only |
| Qwen2.5-3B | 3.09B | 5,886 | 2,082 | NF4 only. Non-Apache license |
| Qwen3-4B | 4.02B | 7,672 | 2,691 | NF4 tight. Planner says "exceeds" at 4k context |
| Phi-4-mini | 3.84B | 7,317 | 2,900 | NF4 tight (200k-vocab FP16 embedding) |
| Mistral-7B-v0.3 | 7.25B | 13,825 | 4,256 | GPU-only impossible. CPU offload only (14.5 GB download) |

Activation memory at long context is the binding constraint, not weights. Qwen2.5-0.5B FP16 needs **+2,217 MiB** above the weights at 4,096 input tokens (historical, and reproduced on 2026-12-19), against a 48 MiB theoretical KV cache.

### Sysmem fallback (Windows driver behaviour)

On this Windows driver, CUDA allocations beyond dedicated VRAM **do not fail**. The driver backs them with shared system memory. Measured on 2026-12-19: Qwen2.5-0.5B FP16 at 6,144–8,192 input tokens reached a peak allocation of 5.2–9.6 GiB on the 4 GiB GPU, and TTFT rose from about 2 s to 63–153 s. A genuine OOM only happened at 12,288 tokens.

Consequences:

* "Maximum successful context/batch" must be reported in two forms: *within dedicated VRAM* and *including fallback*. The framework records `exceeds_dedicated_vram` per trial and reports both capacities in `derived/summary.json`.
* Latency from fallback trials is not comparable with in-VRAM trials.
* Fallback can be disabled per application: NVIDIA Control Panel → Manage 3D Settings → CUDA – Sysmem Fallback Policy → "Prefer No Sysmem Fallback". That is a user-level system setting. It has **not** been changed, and the setting in force must be logged per run.

## 4. CPU and RAM constraints

* `low_cpu_mem_usage=True` keeps loading RAM near one copy of the weights.
* CPU-only FP32 inference needs about 4 bytes/param of RAM: ~2 GiB for 0.5B and ~6 GiB for 1.5B. With about 2 GiB available, **CPU-only runs beyond about 0.5B need other applications closed**. Check `ram_available_gib` first.
* Batch-1 decode on the GPU appears **host-bound** (exploratory, §5). CPU performance state is therefore a likely confounder for GPU latency measurements.

## 5. Measured performance characteristics (exploratory)

From framework runs on 2026-12-19 (`results/runs/20261219T0717*`), Qwen2.5-0.5B FP16, n = 3 per cell:

* Batch-1 decode: TPOT ≈ 75 ms. Mean GPU utilisation 25–30%. NVML `gpu_idle` clock reason in 87% of samples.
* TPOT stays ≈ 75–78 ms from batch 1 to 32, while aggregate output throughput rises from 13.3 to 390 tok/s. GPU energy per output token falls from 1.60 J to 0.13 J.
* The first generation in a fresh process has TTFT ≈ 699 ms, versus ≈ 86 ms after warm-up.

These observations motivate hypotheses H2.1 and H2.2 (research_questions.md). They are not confirmatory results.

## 6. Environmental controls (required for confirmatory runs)

1. AC power connected (`power_plugged` in the manifest).
2. Fixed Windows power mode, recorded manually in `RESEARCH_PROGRESS.md`. The OS does not expose it through the APIs used here.
3. Close GPU-using applications (browser hardware acceleration, video).
4. Let the GPU idle to its idle P-state before starting. Record the starting temperature (it is in the telemetry).
5. Never run two experiments concurrently.
6. Check free disk (≥ 10 GiB after any download) and RAM before loading.
