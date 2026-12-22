# Phase 2C capacity results: `20261221T163201Z_oversub_context_2c_72b785`

| Group | max successful | max practical | direct spill from | inferred spill from | first failure | TTFT ratio at first spill |
|---|---|---|---|---|---|---|
| qwen2.5-0.5b-instruct|gpu-fp16-none-sdpa | 8192 | 3072 | 4096 | 4096 | None | 7.49x at L=4096 |
| qwen2.5-0.5b-instruct|gpu-fp16-none-sdpa-cudnn | 8192 | 8192 | None | None | None | n/a |
| qwen2.5-1.5b-instruct|gpu-fp16-nf4-sdpa | 8192 | 3072 | 4096 | 4096 | None | 4.62x at L=4096 |
| qwen2.5-1.5b-instruct|gpu-fp16-nf4-sdpa-cudnn | 8192 | 8192 | None | None | None | n/a |

## Per length

| Group | L | success | spill MiB (direct) | inferred spill | median TTFT ms | median TPOT ms | peak reserved MiB | practical |
|---|---|---|---|---|---|---|---|---|
| qwen2.5-0.5b-instruct|gpu-fp16-none-sdpa | 256 | 3/3 | 0.0 | False | 51 | 41.4 | 988 | True |
| qwen2.5-0.5b-instruct|gpu-fp16-none-sdpa | 512 | 3/3 | 0.0 | False | 80 | 38.4 | 1018 | True |
| qwen2.5-0.5b-instruct|gpu-fp16-none-sdpa | 1024 | 3/3 | 0.0 | False | 210 | 42.7 | 1152 | True |
| qwen2.5-0.5b-instruct|gpu-fp16-none-sdpa | 2048 | 3/3 | 0.0 | False | 626 | 39.2 | 1616 | True |
| qwen2.5-0.5b-instruct|gpu-fp16-none-sdpa | 3072 | 3/3 | 0.0 | False | 1338 | 39.2 | 2642 | True |
| qwen2.5-0.5b-instruct|gpu-fp16-none-sdpa | 4096 | 3/3 | 576.0 | True | 15725 | 81.7 | 4434 | False |
| qwen2.5-0.5b-instruct|gpu-fp16-none-sdpa | 5120 | 3/3 | 2800.0 | True | 61262 | 80.5 | 7234 | False |
| qwen2.5-0.5b-instruct|gpu-fp16-none-sdpa | 6144 | 3/3 | 2148.0 | True | 45897 | 74.7 | 9250 | False |
| qwen2.5-0.5b-instruct|gpu-fp16-none-sdpa | 8192 | 3/3 | 3776.0 | True | 110155 | 57.0 | 9914 | False |
| qwen2.5-0.5b-instruct|gpu-fp16-none-sdpa-cudnn | 256 | 3/3 | 0.0 | False | 53 | 55.9 | 984 | True |
| qwen2.5-0.5b-instruct|gpu-fp16-none-sdpa-cudnn | 512 | 3/3 | 0.0 | False | 227 | 38.1 | 1010 | True |
| qwen2.5-0.5b-instruct|gpu-fp16-none-sdpa-cudnn | 1024 | 3/3 | 0.0 | False | 213 | 28.2 | 1036 | True |
| qwen2.5-0.5b-instruct|gpu-fp16-none-sdpa-cudnn | 2048 | 3/3 | 0.0 | False | 315 | 55.6 | 1096 | True |
| qwen2.5-0.5b-instruct|gpu-fp16-none-sdpa-cudnn | 3072 | 3/3 | 0.0 | False | 404 | 69.4 | 1200 | True |
| qwen2.5-0.5b-instruct|gpu-fp16-none-sdpa-cudnn | 4096 | 3/3 | 0.0 | False | 568 | 76.8 | 1314 | True |
| qwen2.5-0.5b-instruct|gpu-fp16-none-sdpa-cudnn | 5120 | 3/3 | 0.0 | False | 634 | 74.5 | 1458 | True |
| qwen2.5-0.5b-instruct|gpu-fp16-none-sdpa-cudnn | 6144 | 3/3 | 0.0 | False | 713 | 61.2 | 1632 | True |
| qwen2.5-0.5b-instruct|gpu-fp16-none-sdpa-cudnn | 8192 | 3/3 | 0.0 | False | 1064 | 54.0 | 1860 | True |
| qwen2.5-1.5b-instruct|gpu-fp16-nf4-sdpa | 256 | 3/3 | 0.0 | False | 143 | 78.9 | 1252 | True |
| qwen2.5-1.5b-instruct|gpu-fp16-nf4-sdpa | 512 | 3/3 | 0.0 | False | 269 | 79.5 | 1262 | True |
| qwen2.5-1.5b-instruct|gpu-fp16-nf4-sdpa | 1024 | 3/3 | 0.0 | False | 441 | 80.3 | 1378 | True |
| qwen2.5-1.5b-instruct|gpu-fp16-nf4-sdpa | 2048 | 3/3 | 0.0 | False | 1020 | 83.5 | 1780 | True |
| qwen2.5-1.5b-instruct|gpu-fp16-nf4-sdpa | 3072 | 3/3 | 0.0 | False | 1964 | 92.2 | 2644 | True |
| qwen2.5-1.5b-instruct|gpu-fp16-nf4-sdpa | 4096 | 3/3 | 448.0 | True | 12812 | 77.3 | 4180 | False |
| qwen2.5-1.5b-instruct|gpu-fp16-nf4-sdpa | 5120 | 3/3 | 2400.0 | True | 54027 | 77.7 | 6580 | False |
| qwen2.5-1.5b-instruct|gpu-fp16-nf4-sdpa | 6144 | 3/3 | 3456.0 | True | 84384 | 85.3 | 10036 | False |
| qwen2.5-1.5b-instruct|gpu-fp16-nf4-sdpa | 8192 | 3/3 | 128.0 | True | 116453 | 93.3 | 10036 | False |
| qwen2.5-1.5b-instruct|gpu-fp16-nf4-sdpa-cudnn | 256 | 3/3 | 0.0 | False | 135 | 82.6 | 1252 | True |
| qwen2.5-1.5b-instruct|gpu-fp16-nf4-sdpa-cudnn | 512 | 3/3 | 0.0 | False | 357 | 77.5 | 1262 | True |
| qwen2.5-1.5b-instruct|gpu-fp16-nf4-sdpa-cudnn | 1024 | 3/3 | 0.0 | False | 489 | 119.1 | 1310 | True |
| qwen2.5-1.5b-instruct|gpu-fp16-nf4-sdpa-cudnn | 2048 | 3/3 | 0.0 | False | 593 | 102.4 | 1436 | True |
| qwen2.5-1.5b-instruct|gpu-fp16-nf4-sdpa-cudnn | 3072 | 3/3 | 0.0 | False | 942 | 99.3 | 1598 | True |
| qwen2.5-1.5b-instruct|gpu-fp16-nf4-sdpa-cudnn | 4096 | 3/3 | 0.0 | False | 1259 | 74.2 | 1808 | True |
| qwen2.5-1.5b-instruct|gpu-fp16-nf4-sdpa-cudnn | 5120 | 3/3 | 0.0 | False | 1559 | 70.4 | 2072 | True |
| qwen2.5-1.5b-instruct|gpu-fp16-nf4-sdpa-cudnn | 6144 | 3/3 | 0.0 | False | 1873 | 69.1 | 2390 | True |
| qwen2.5-1.5b-instruct|gpu-fp16-nf4-sdpa-cudnn | 8192 | 3/3 | 0.0 | False | 2468 | 70.7 | 2810 | True |

## H-C1: holds

- qwen2.5-0.5b-instruct|gpu-fp16-none-sdpa: direct oversubscription threshold <= 6144: observed 4096 -> holds
- qwen2.5-0.5b-instruct|gpu-fp16-none-sdpa: max practical context <= 5120: observed 3072 -> holds
- qwen2.5-0.5b-instruct|gpu-fp16-none-sdpa-cudnn: max practical context == 8192: observed 8192 -> holds
- qwen2.5-0.5b-instruct|gpu-fp16-none-sdpa-cudnn: no direct spill at any length: observed None -> holds
- qwen2.5-1.5b-instruct|gpu-fp16-nf4-sdpa: direct oversubscription threshold <= 6144: observed 4096 -> holds
- qwen2.5-1.5b-instruct|gpu-fp16-nf4-sdpa: max practical context <= 5120: observed 3072 -> holds
- qwen2.5-1.5b-instruct|gpu-fp16-nf4-sdpa-cudnn: max practical context == 8192: observed 8192 -> holds
- qwen2.5-1.5b-instruct|gpu-fp16-nf4-sdpa-cudnn: no direct spill at any length: observed None -> holds
