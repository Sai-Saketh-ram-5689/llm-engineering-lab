# Phase 2D attention probe: generated tables

Source: `results/diagnostics/phase2d_attention_20261219T080254Z`. Diagnostic and exploratory. Power during the probe: {'ac_power': False, 'battery_percent': 54}. Memory values are allocator measurements and do not depend on the power state. Timings are only indicative.

## Raw SDPA, Qwen2.5-0.5B shapes (Hq=14, Hkv=2, D=64, FP16, B=1)

Peak extra = peak allocated during the call minus allocated before it (inputs excluded; repeat_kv expansion included). Theory uses the backend that was observed.

| L | GQA handling | mask | requested | reduced-precision math | observed backend | peak extra MiB | theory MiB | measured/theory | median ms |
|---|---|---|---|---|---|---|---|---|---|
| 1024 | repeat_kv | none_causal | default | False | efficient | 5.2 | 5.3 | 0.99 | 1.06 |
| 1024 | repeat_kv | none_causal | default | True | efficient | 5.2 | 5.3 | 0.99 | 1.07 |
| 1024 | repeat_kv | none_causal | math | False | math (fp32 GEMMs) | 147.5 | 127.8 | 1.15 | 7.90 |
| 1024 | repeat_kv | none_causal | math | True | math (fp16 GEMMs) | 77.3 | 61.2 | 1.26 | 4.25 |
| 1024 | repeat_kv | none_causal | efficient | False | efficient | 5.2 | 5.3 | 0.99 | 1.07 |
| 1024 | repeat_kv | none_causal | flash | False | error | | | | |
| 1024 | repeat_kv | none_causal | cudnn | False | cudnn | 5.3 | 5.3 | 0.99 | 1.06 |
| 1024 | enable_gqa | none_causal | default | False | math (fp32 GEMMs) | 145.0 | 118.2 | 1.23 | 8.52 |
| 1024 | enable_gqa | none_causal | default | True | math (fp16 GEMMs) | 77.3 | 57.8 | 1.34 | 3.76 |
| 1024 | enable_gqa | none_causal | math | False | math (fp32 GEMMs) | 145.0 | 118.2 | 1.23 | 7.83 |
| 1024 | enable_gqa | none_causal | math | True | math (fp16 GEMMs) | 77.3 | 57.8 | 1.34 | 4.03 |
| 1024 | enable_gqa | none_causal | efficient | False | error | | | | |
| 1024 | enable_gqa | none_causal | flash | False | error | | | | |
| 1024 | enable_gqa | none_causal | cudnn | False | cudnn | 1.8 | 1.8 | 0.97 | 1.05 |
| 2048 | repeat_kv | none_causal | default | False | efficient | 10.5 | 10.6 | 0.99 | 1.50 |
| 2048 | repeat_kv | none_causal | default | True | efficient | 10.5 | 10.6 | 0.99 | 1.77 |
| 2048 | repeat_kv | none_causal | math | False | math (fp32 GEMMs) | 555.0 | 479.5 | 1.16 | 27.59 |
| 2048 | repeat_kv | none_causal | math | True | math (fp16 GEMMs) | 299.0 | 234.5 | 1.28 | 12.55 |
| 2048 | repeat_kv | none_causal | efficient | False | efficient | 10.5 | 10.6 | 0.99 | 1.35 |
| 2048 | repeat_kv | none_causal | flash | False | error | | | | |
| 2048 | repeat_kv | none_causal | cudnn | False | cudnn | 10.5 | 10.6 | 0.99 | 1.10 |
| 2048 | repeat_kv | bool_4d | default | False | efficient | 19.0 | 14.6 | 1.30 | 2.68 |
| 2048 | repeat_kv | bool_4d | default | True | efficient | 19.0 | 14.6 | 1.30 | 2.52 |
| 2048 | repeat_kv | bool_4d | math | False | math (fp32 GEMMs) | 547.5 | 483.5 | 1.13 | 27.69 |
| 2048 | repeat_kv | bool_4d | math | True | math (fp16 GEMMs) | 299.0 | 238.5 | 1.25 | 13.01 |
| 2048 | repeat_kv | bool_4d | efficient | False | efficient | 19.0 | 14.6 | 1.30 | 2.73 |
| 2048 | repeat_kv | bool_4d | flash | False | error | | | | |
| 2048 | repeat_kv | bool_4d | cudnn | False | cudnn | 19.0 | 14.6 | 1.30 | 2.73 |
| 2048 | repeat_kv | float_4d | default | False | efficient | 12.0 | 18.6 | 0.64 | 2.02 |
| 2048 | repeat_kv | float_4d | default | True | efficient | 12.0 | 18.6 | 0.64 | 2.66 |
| 2048 | repeat_kv | float_4d | math | False | math (fp32 GEMMs) | 539.5 | 487.5 | 1.11 | 26.11 |
| 2048 | repeat_kv | float_4d | math | True | math (fp16 GEMMs) | 292.0 | 242.5 | 1.20 | 12.71 |
| 2048 | repeat_kv | float_4d | efficient | False | efficient | 12.0 | 18.6 | 0.64 | 2.44 |
| 2048 | repeat_kv | float_4d | flash | False | error | | | | |
| 2048 | repeat_kv | float_4d | cudnn | False | cudnn | 12.0 | 18.6 | 0.64 | 3.28 |
| 2048 | enable_gqa | none_causal | default | False | math (fp32 GEMMs) | 550.0 | 460.5 | 1.19 | 29.41 |
| 2048 | enable_gqa | none_causal | default | True | math (fp16 GEMMs) | 299.0 | 227.5 | 1.31 | 13.31 |
| 2048 | enable_gqa | none_causal | math | False | math (fp32 GEMMs) | 550.0 | 460.5 | 1.19 | 26.91 |
| 2048 | enable_gqa | none_causal | math | True | math (fp16 GEMMs) | 299.0 | 227.5 | 1.31 | 12.26 |
| 2048 | enable_gqa | none_causal | efficient | False | error | | | | |
| 2048 | enable_gqa | none_causal | flash | False | error | | | | |
| 2048 | enable_gqa | none_causal | cudnn | False | cudnn | 3.5 | 3.6 | 0.97 | 1.50 |
| 2048 | enable_gqa | bool_4d | default | False | math (fp32 GEMMs) | 542.0 | 464.5 | 1.17 | 26.80 |
| 2048 | enable_gqa | bool_4d | default | True | math (fp16 GEMMs) | 299.0 | 231.5 | 1.29 | 11.83 |
| 2048 | enable_gqa | bool_4d | math | False | math (fp32 GEMMs) | 542.0 | 464.5 | 1.17 | 27.01 |
| 2048 | enable_gqa | bool_4d | math | True | math (fp16 GEMMs) | 299.0 | 231.5 | 1.29 | 12.27 |
| 2048 | enable_gqa | bool_4d | efficient | False | error | | | | |
| 2048 | enable_gqa | bool_4d | flash | False | error | | | | |
| 2048 | enable_gqa | bool_4d | cudnn | False | cudnn | 12.0 | 7.6 | 1.58 | 2.94 |
| 2048 | enable_gqa | float_4d | default | False | math (fp32 GEMMs) | 535.0 | 468.5 | 1.14 | 28.68 |
| 2048 | enable_gqa | float_4d | default | True | math (fp16 GEMMs) | 292.0 | 235.5 | 1.24 | 11.77 |
| 2048 | enable_gqa | float_4d | math | False | math (fp32 GEMMs) | 535.0 | 468.5 | 1.14 | 26.07 |
| 2048 | enable_gqa | float_4d | math | True | math (fp16 GEMMs) | 292.0 | 235.5 | 1.24 | 12.43 |
| 2048 | enable_gqa | float_4d | efficient | False | error | | | | |
| 2048 | enable_gqa | float_4d | flash | False | error | | | | |
| 2048 | enable_gqa | float_4d | cudnn | False | cudnn | 4.0 | 11.6 | 0.34 | 2.32 |
| 4096 | repeat_kv | none_causal | default | False | efficient | 21.0 | 21.2 | 0.99 | 3.43 |
| 4096 | repeat_kv | none_causal | default | True | efficient | 21.0 | 21.2 | 0.99 | 4.31 |
| 4096 | repeat_kv | none_causal | math | False | math (fp32 GEMMs) | 2150.1 | 1855.0 | 1.16 | 119.67 |
| 4096 | repeat_kv | none_causal | math | True | math (fp16 GEMMs) | 1173.1 | 917.0 | 1.28 | 61.02 |
| 4096 | repeat_kv | none_causal | efficient | False | efficient | 21.0 | 21.2 | 0.99 | 4.82 |
| 4096 | repeat_kv | none_causal | flash | False | error | | | | |
| 4096 | repeat_kv | none_causal | cudnn | False | cudnn | 21.0 | 21.2 | 0.99 | 3.91 |
| 4096 | enable_gqa | none_causal | default | False | math (fp32 GEMMs) | 2140.1 | 1817.0 | 1.18 | 119.87 |
| 4096 | enable_gqa | none_causal | default | True | math (fp16 GEMMs) | 1173.1 | 903.0 | 1.30 | 59.06 |
| 4096 | enable_gqa | none_causal | math | False | math (fp32 GEMMs) | 2140.1 | 1817.0 | 1.18 | 119.68 |
| 4096 | enable_gqa | none_causal | math | True | math (fp16 GEMMs) | 1173.1 | 903.0 | 1.30 | 57.93 |
| 4096 | enable_gqa | none_causal | efficient | False | error | | | | |
| 4096 | enable_gqa | none_causal | flash | False | error | | | | |
| 4096 | enable_gqa | none_causal | cudnn | False | cudnn | 7.0 | 7.2 | 0.97 | 3.15 |
| 8192 | repeat_kv | none_causal | default | False | skipped_budget | | | | |
| 8192 | repeat_kv | none_causal | default | True | skipped_budget | | | | |
| 8192 | repeat_kv | none_causal | math | False | skipped_budget | | | | |
| 8192 | repeat_kv | none_causal | math | True | skipped_budget | | | | |
| 8192 | repeat_kv | none_causal | efficient | False | efficient | 42.0 | 42.4 | 0.99 | 20.22 |
| 8192 | repeat_kv | none_causal | flash | False | error | | | | |
| 8192 | repeat_kv | none_causal | cudnn | False | cudnn | 42.0 | 42.4 | 0.99 | 14.18 |
| 8192 | enable_gqa | none_causal | default | False | skipped_budget | | | | |
| 8192 | enable_gqa | none_causal | default | True | skipped_budget | | | | |
| 8192 | enable_gqa | none_causal | math | False | skipped_budget | | | | |
| 8192 | enable_gqa | none_causal | math | True | skipped_budget | | | | |
| 8192 | enable_gqa | none_causal | efficient | False | error | | | | |
| 8192 | enable_gqa | none_causal | flash | False | error | | | | |
| 8192 | enable_gqa | none_causal | cudnn | False | cudnn | 14.0 | 14.4 | 0.97 | 13.97 |

## Model-level prefill, Qwen2.5-0.5B FP16 (logits_to_keep=1, B=1)

| attention | SDPA backend restriction | L | status | observed backend | peak extra MiB | median ms |
|---|---|---|---|---|---|---|
| eager | - | 1024 | ok | unfused (fp16 scores, fp32 softmax output) | 137.9 | 215 |
| eager | - | 2048 | ok | unfused (fp16 scores, fp32 softmax output) | 502.0 | 692 |
| eager | - | 4096 | ok | unfused (fp16 scores, fp32 softmax output) | 1915.0 | 1859 |
| sdpa | default | 1024 | ok | math (fp32 GEMMs) | 165.6 | 301 |
| sdpa | default | 2048 | ok | math (fp32 GEMMs) | 589.0 | 958 |
| sdpa | default | 4096 | ok | math (fp32 GEMMs) | 2217.1 | 6002 |
| sdpa | math | 1024 | ok | math (fp32 GEMMs) | 165.6 | 302 |
| sdpa | math | 2048 | ok | math (fp32 GEMMs) | 589.0 | 950 |
| sdpa | math | 4096 | ok | math (fp32 GEMMs) | 2217.1 | 7300 |
| sdpa | efficient | 1024 | error (No available kernel. Aborting execution.) |  |  |  |
| sdpa | efficient | 2048 | error (No available kernel. Aborting execution.) |  |  |  |
| sdpa | efficient | 4096 | error (No available kernel. Aborting execution.) |  |  |  |
| sdpa | flash | 1024 | error (No available kernel. Aborting execution.) |  |  |  |
| sdpa | flash | 2048 | error (No available kernel. Aborting execution.) |  |  |  |
| sdpa | flash | 4096 | error (No available kernel. Aborting execution.) |  |  |  |
| sdpa | cudnn | 1024 | ok | cudnn | 48.3 | 154 |
| sdpa | cudnn | 2048 | ok | cudnn | 95.5 | 651 |
| sdpa | cudnn | 4096 | ok | cudnn | 191.0 | 664 |

## Dispatch evidence

- SDPA priority order: FLASH_ATTENTION, EFFICIENT_ATTENTION, MATH, CUDNN_ATTENTION, OVERRIDEABLE
- `_fused_sdp_choice`, prefill call as made by Transformers (enable_gqa, no mask, causal): **MATH**
- Same call shape, decode step (q_len 1): **MATH**
- Same call with K/V repeated to 14 heads: **EFFICIENT_ATTENTION**
- Eligibility with enable_gqa: efficient_gqa False, flash_gqa False, cudnn_gqa True
- torch warning: `For dense input, both fused kernels require query, key and value to have the same num_heads. Query.sizes(): [1, 14, 256, 64], Key sizes(): [1, 2, 256, 64], Value sizes(): [1, 2, 256, 64] instead. To broadcast dense input`
- torch warning: `Torch was not compiled with flash attention. (function can_use_flash_attention)`

## Numerical agreement with eager (last-token logits, 32 greedy tokens)

| L | variant | max abs logit diff | mean abs logit diff | argmax equal | greedy tokens equal |
|---|---|---|---|---|---|
| 512 | sdpa_math | 0.0508 | 0.00989 | True | 32/32 |
| 512 | sdpa_cudnn | 0.0469 | 0.00843 | True | 32/32 |
| 2048 | sdpa_math | 0.0410 | 0.00710 | True | 32/32 |
| 2048 | sdpa_cudnn | 0.0410 | 0.00948 | True | 32/32 |
| 4096 | sdpa_math | 0.0312 | 0.00483 | True | 32/32 |
| 4096 | sdpa_cudnn | 0.0254 | 0.00423 | True | 32/32 |
