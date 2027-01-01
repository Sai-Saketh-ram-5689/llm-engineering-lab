# Phase 2B session elapsed-time diagnostic (exploratory)

Not part of the registered analysis; no inputs, exclusions or decisions were changed.

| session | elapsed s | measured inference s | warm-up+probe s | gaps within groups s | n gaps >10 s | between groups s | loads s | cool-down wait s | unaccounted s |
|---|---|---|---|---|---|---|---|---|---|
| 20261219T084353Z_confirm_batch_scaling_s1_f3c162 | 771 | 572 | 85 | 90 | 0 | 13 | 8 | 88 | 11 |
| 20261219T090656Z_confirm_batch_scaling_s2_a2cea1 | 1052 | 900 | 122 | 3 | 0 | 11 | 10 | 0 | 15 |
| 20261219T093443Z_confirm_batch_scaling_s3_172f4a | 982 | 791 | 153 | 3 | 0 | 14 | 12 | 0 | 21 |

## Matched cells (mean over successful measured trials)

| cell | session | n | e2e ms | TPOT ms | pre-trial °C | mean °C | clock MHz | power W | CPU % | throttle reasons |
|---|---|---|---|---|---|---|---|---|---|---|
| qwen2.5-0.5b-instruct|gpu-fp16-nf4-sdpa|1 | s1 | 10 | 2759 | 42.9 | 68 | 67 | 1298 | 21.6 | 34 | gpu_idle 100% |
| qwen2.5-0.5b-instruct|gpu-fp16-nf4-sdpa|1 | 20261219 | 10 | 3140 | 48.9 | 68 | 67 | 1265 | 21.7 | 28 | gpu_idle 100% |
| qwen2.5-0.5b-instruct|gpu-fp16-nf4-sdpa|1 | 20261219 | 10 | 3807 | 59.3 | 65 | 64 | 1170 | 20.0 | 29 | gpu_idle 100% |
| qwen2.5-0.5b-instruct|gpu-fp16-nf4-sdpa|16 | s1 | 10 | 3246 | 47.9 | 69 | 70 | 1899 | 48.3 | 36 | gpu_idle 40%, sw_power_cap 40% |
| qwen2.5-0.5b-instruct|gpu-fp16-nf4-sdpa|16 | 20261219 | 10 | 3131 | 46.0 | 68 | 71 | 1876 | 47.1 | 22 | gpu_idle 80%, sw_power_cap 30% |
| qwen2.5-0.5b-instruct|gpu-fp16-nf4-sdpa|16 | 20261219 | 10 | 4264 | 63.5 | 66 | 67 | 1709 | 38.8 | 30 | gpu_idle 70%, sw_power_cap 40% |
| qwen2.5-0.5b-instruct|gpu-fp16-nf4-sdpa|2 | s1 | 10 | 2847 | 44.1 | 70 | 68 | 1543 | 28.8 | 37 | gpu_idle 100%, sw_power_cap 30% |
| qwen2.5-0.5b-instruct|gpu-fp16-nf4-sdpa|2 | 20261219 | 10 | 3677 | 57.2 | 70 | 68 | 1324 | 25.6 | 31 | gpu_idle 100%, sw_power_cap 20% |
| qwen2.5-0.5b-instruct|gpu-fp16-nf4-sdpa|2 | 20261219 | 10 | 4288 | 66.7 | 64 | 63 | 1091 | 18.4 | 29 | gpu_idle 100% |
| qwen2.5-0.5b-instruct|gpu-fp16-nf4-sdpa|32 | s1 | 10 | 3566 | 49.5 | 68 | 71 | 1833 | 53.9 | 37 | gpu_idle 70%, sw_power_cap 80% |
| qwen2.5-0.5b-instruct|gpu-fp16-nf4-sdpa|32 | 20261219 | 10 | 3652 | 51.5 | 70 | 72 | 1905 | 57.5 | 23 | gpu_idle 40%, sw_power_cap 100% |
| qwen2.5-0.5b-instruct|gpu-fp16-nf4-sdpa|32 | 20261219 | 10 | 5534 | 80.0 | 65 | 68 | 1629 | 41.2 | 31 | gpu_idle 80%, sw_power_cap 70% |
| qwen2.5-0.5b-instruct|gpu-fp16-nf4-sdpa|4 | s1 | 10 | 2933 | 45.2 | 67 | 67 | 1651 | 27.9 | 36 | gpu_idle 100%, sw_power_cap 10% |
| qwen2.5-0.5b-instruct|gpu-fp16-nf4-sdpa|4 | 20261219 | 10 | 3653 | 56.3 | 68 | 67 | 1394 | 25.9 | 27 | gpu_idle 100% |
| qwen2.5-0.5b-instruct|gpu-fp16-nf4-sdpa|4 | 20261219 | 10 | 4937 | 76.1 | 64 | 64 | 1144 | 19.6 | 30 | gpu_idle 100% |
| qwen2.5-0.5b-instruct|gpu-fp16-nf4-sdpa|8 | s1 | 10 | 3290 | 50.0 | 66 | 67 | 1769 | 35.6 | 37 | gpu_idle 100% |
| qwen2.5-0.5b-instruct|gpu-fp16-nf4-sdpa|8 | 20261219 | 10 | 3155 | 47.7 | 69 | 70 | 1781 | 37.4 | 25 | gpu_idle 100%, sw_power_cap 30% |
| qwen2.5-0.5b-instruct|gpu-fp16-nf4-sdpa|8 | 20261219 | 10 | 3963 | 60.2 | 64 | 64 | 1618 | 32.7 | 26 | gpu_idle 100%, sw_power_cap 20% |
| qwen2.5-0.5b-instruct|gpu-fp16-none-sdpa|1 | s1 | 10 | 2281 | 35.4 | 74 | 73 | 1584 | 31.0 | 33 | gpu_idle 80%, sw_power_cap 20% |
| qwen2.5-0.5b-instruct|gpu-fp16-none-sdpa|1 | 20261219 | 10 | 4991 | 77.8 | 62 | 62 | 663 | 15.2 | 28 | gpu_idle 100% |
| qwen2.5-0.5b-instruct|gpu-fp16-none-sdpa|1 | 20261219 | 10 | 2278 | 35.5 | 72 | 70 | 1737 | 36.7 | 27 | gpu_idle 50%, sw_power_cap 10% |
| qwen2.5-0.5b-instruct|gpu-fp16-none-sdpa|16 | s1 | 10 | 2490 | 36.2 | 75 | 76 | 1904 | 55.8 | 32 | gpu_idle 20%, sw_power_cap 50% |
| qwen2.5-0.5b-instruct|gpu-fp16-none-sdpa|16 | 20261219 | 10 | 5106 | 75.8 | 61 | 62 | 1490 | 27.1 | 28 | gpu_idle 100% |
| qwen2.5-0.5b-instruct|gpu-fp16-none-sdpa|16 | 20261219 | 10 | 2397 | 34.7 | 71 | 72 | 1915 | 53.6 | 25 | gpu_idle 50%, sw_power_cap 50% |
| qwen2.5-0.5b-instruct|gpu-fp16-none-sdpa|2 | s1 | 10 | 2373 | 37.0 | 75 | 74 | 1809 | 37.5 | 33 | gpu_idle 80%, sw_power_cap 30% |
| qwen2.5-0.5b-instruct|gpu-fp16-none-sdpa|2 | 20261219 | 10 | 5035 | 78.5 | 63 | 62 | 906 | 16.6 | 27 | gpu_idle 100% |
| qwen2.5-0.5b-instruct|gpu-fp16-none-sdpa|2 | 20261219 | 10 | 2342 | 36.5 | 73 | 71 | 1895 | 41.9 | 26 | gpu_idle 70%, sw_power_cap 30% |
| qwen2.5-0.5b-instruct|gpu-fp16-none-sdpa|32 | s1 | 10 | 2862 | 38.6 | 74 | 77 | 1813 | 58.6 | 32 | gpu_idle 60%, sw_power_cap 100% |
| qwen2.5-0.5b-instruct|gpu-fp16-none-sdpa|32 | 20261219 | 10 | 5339 | 76.8 | 62 | 66 | 1841 | 44.1 | 25 | gpu_idle 80%, sw_power_cap 70% |
| qwen2.5-0.5b-instruct|gpu-fp16-none-sdpa|32 | 20261219 | 10 | 2751 | 37.3 | 72 | 74 | 1890 | 62.5 | 25 | gpu_idle 50%, sw_power_cap 100% |
| qwen2.5-0.5b-instruct|gpu-fp16-none-sdpa|4 | s1 | 10 | 2329 | 36.0 | 76 | 75 | 1881 | 44.2 | 32 | gpu_idle 60%, sw_power_cap 50% |
| qwen2.5-0.5b-instruct|gpu-fp16-none-sdpa|4 | 20261219 | 10 | 4976 | 77.3 | 61 | 61 | 894 | 14.7 | 27 | gpu_idle 100% |
| qwen2.5-0.5b-instruct|gpu-fp16-none-sdpa|4 | 20261219 | 10 | 2308 | 35.6 | 71 | 71 | 1872 | 39.9 | 26 | gpu_idle 90%, sw_power_cap 30% |
| qwen2.5-0.5b-instruct|gpu-fp16-none-sdpa|8 | s1 | 10 | 2437 | 36.8 | 74 | 75 | 1890 | 46.5 | 34 | gpu_idle 40%, sw_power_cap 10% |
| qwen2.5-0.5b-instruct|gpu-fp16-none-sdpa|8 | 20261219 | 10 | 5044 | 77.0 | 62 | 62 | 1198 | 20.1 | 26 | gpu_idle 100%, sw_power_cap 10% |
| qwen2.5-0.5b-instruct|gpu-fp16-none-sdpa|8 | 20261219 | 10 | 2343 | 35.3 | 72 | 72 | 1912 | 46.7 | 25 | gpu_idle 50%, sw_power_cap 30% |
| qwen2.5-1.5b-instruct|gpu-fp16-nf4-sdpa|1 | s1 | 10 | 3335 | 51.2 | 76 | 75 | 1718 | 38.9 | 33 | gpu_idle 100%, sw_power_cap 40% |
| qwen2.5-1.5b-instruct|gpu-fp16-nf4-sdpa|1 | 20261219 | 10 | 5985 | 93.0 | 71 | 69 | 1172 | 24.4 | 28 | gpu_idle 100%, sw_power_cap 20% |
| qwen2.5-1.5b-instruct|gpu-fp16-nf4-sdpa|1 | 20261219 | 10 | 5736 | 89.3 | 72 | 70 | 1291 | 24.2 | 28 | gpu_idle 100%, sw_power_cap 20% |
| qwen2.5-1.5b-instruct|gpu-fp16-nf4-sdpa|16 | s1 | 10 | 4162 | 56.0 | 74 | 78 | 1783 | 58.8 | 32 | gpu_idle 70%, sw_power_cap 100% |
| qwen2.5-1.5b-instruct|gpu-fp16-nf4-sdpa|16 | 20261219 | 10 | 6568 | 94.4 | 72 | 74 | 1886 | 54.2 | 26 | gpu_idle 40%, sw_power_cap 100% |
| qwen2.5-1.5b-instruct|gpu-fp16-nf4-sdpa|16 | 20261219 | 10 | 6568 | 94.7 | 72 | 74 | 1880 | 53.9 | 27 | gpu_idle 40%, sw_power_cap 100% |
| qwen2.5-1.5b-instruct|gpu-fp16-nf4-sdpa|2 | s1 | 10 | 3465 | 52.3 | 75 | 76 | 1801 | 45.3 | 35 | gpu_idle 90%, sw_power_cap 30% |
| qwen2.5-1.5b-instruct|gpu-fp16-nf4-sdpa|2 | 20261219 | 10 | 6436 | 100.0 | 74 | 71 | 1271 | 25.3 | 29 | gpu_idle 100%, sw_power_cap 30% |
| qwen2.5-1.5b-instruct|gpu-fp16-nf4-sdpa|2 | 20261219 | 10 | 5619 | 86.9 | 72 | 71 | 1399 | 29.3 | 30 | gpu_idle 100%, sw_power_cap 40% |
| qwen2.5-1.5b-instruct|gpu-fp16-nf4-sdpa|32 | s1 | 10 | 5691 | 71.5 | 75 | 79 | 1792 | 64.3 | 30 | gpu_idle 60%, sw_power_cap 100% |
| qwen2.5-1.5b-instruct|gpu-fp16-nf4-sdpa|32 | 20261219 | 10 | 7453 | 99.3 | 70 | 74 | 1852 | 59.5 | 27 | gpu_idle 80%, sw_power_cap 100% |
| qwen2.5-1.5b-instruct|gpu-fp16-nf4-sdpa|32 | 20261219 | 10 | 8049 | 108.5 | 71 | 75 | 1856 | 57.8 | 30 | gpu_idle 70%, sw_power_cap 100% |
| qwen2.5-1.5b-instruct|gpu-fp16-nf4-sdpa|4 | s1 | 10 | 3449 | 49.8 | 75 | 77 | 1817 | 49.9 | 32 | gpu_idle 40%, sw_power_cap 60% |
| qwen2.5-1.5b-instruct|gpu-fp16-nf4-sdpa|4 | 20261219 | 10 | 6302 | 96.1 | 72 | 72 | 1664 | 33.6 | 32 | gpu_idle 90%, sw_power_cap 40% |
| qwen2.5-1.5b-instruct|gpu-fp16-nf4-sdpa|4 | 20261219 | 10 | 5820 | 88.9 | 72 | 72 | 1798 | 38.8 | 30 | gpu_idle 90%, sw_power_cap 50% |
| qwen2.5-1.5b-instruct|gpu-fp16-nf4-sdpa|8 | s1 | 10 | 3728 | 52.6 | 74 | 78 | 1827 | 56.4 | 30 | gpu_idle 60%, sw_power_cap 100% |
| qwen2.5-1.5b-instruct|gpu-fp16-nf4-sdpa|8 | 20261219 | 10 | 6399 | 95.8 | 72 | 73 | 1792 | 43.1 | 31 | gpu_idle 70%, sw_power_cap 70% |
| qwen2.5-1.5b-instruct|gpu-fp16-nf4-sdpa|8 | 20261219 | 10 | 6080 | 91.1 | 73 | 74 | 1860 | 46.8 | 28 | gpu_idle 80%, sw_power_cap 90% |
