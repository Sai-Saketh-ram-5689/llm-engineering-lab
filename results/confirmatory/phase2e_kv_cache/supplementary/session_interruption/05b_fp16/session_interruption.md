# Phase 2E session-interruption supplementary analysis (exploratory, unregistered)

Exploratory and unregistered. The registered analysis is unchanged and reported separately.

Sessions detected: 2 (new session = pause of at least 600 s)

* session 0: start 2026-12-21T22:43:11.126000+05:30, 79 records, 57 measured
* session 1: start 2026-12-21T23:36:49.802000+05:30, 125 records, 103 measured

## Comparison pairs
* complete pairs: 80; within one session: 79; **split across the interruption: 1**
  * ['qwen2.5-0.5b-instruct', 'gpu-fp16-none-sdpa', 512, 128, 1] rep 7 (on: session 1, off: session 0)

## Matched cells (16 of 16 cells have trials in both sessions)

| metric | post/pre (geometric mean) | 95% CI (bootstrap over cells) | cells |
|---|---|---|---|
| e2e_ms | 0.857 | 0.796 to 0.920 | 16 |
| ttft_ms | 1.093 | 0.928 to 1.353 | 16 |
| tpot_ms | 0.845 | 0.779 to 0.914 | 16 |
| gpu_energy_per_output_token_j | 1.012 | 0.960 to 1.065 | 16 |
| gpu_power_mean_w | 1.108 | 1.036 to 1.192 | 16 |
| gpu_graphics_clock_mean_mhz | 1.140 | 1.070 to 1.222 | 16 |

## Temperature, clocks and throttling by session (median, IQR)
* session 0 (n=57): pre_trial_gpu_temp_c 70.0 [67.0, 75.0]; gpu_temp_mean_c 70.2 [67.7, 73.3]; gpu_graphics_clock_mean_mhz 1746.9 [1143.1, 1803.2]; gpu_power_mean_w 40.0 [22.2, 59.0]; throttle masks {'0': 1, '1': 20, '36': 1, '4': 12, '5': 23}
* session 1 (n=103): pre_trial_gpu_temp_c 73.0 [69.0, 75.0]; gpu_temp_mean_c 73.8 [70.3, 75.8]; gpu_graphics_clock_mean_mhz 1769.7 [1417.9, 1848.6]; gpu_power_mean_w 40.7 [25.2, 60.6]; throttle masks {'0': 6, '1': 40, '4': 28, '5': 29}

## Cold restart
```
{
 "first_trials_after_restart_vs_same_cell_later": {
  "n": 6,
  "ratio": 0.9324600326363739,
  "ci95": [
   0.7968219417267255,
   1.0949549826650196
  ],
  "first_k": 6
 },
 "cold_probes_(session,e2e_ms,ttft_ms)": [
  [
   0,
   2783.0044999991514,
   981.1903999998322
  ],
  [
   1,
   5482.5189000002865,
   616.8061999997008
  ]
 ]
}
```
