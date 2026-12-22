# Phase 2E KV-cache paired results

Records 320, usable pairs 160, dropped pairs 0.

| Model | Config | in | out | B | pairs | median E2E cache / no-cache ms | geo-mean ratio [95% CI] | cache faster | Holm p | decision |
|---|---|---|---|---|---|---|---|---|---|---|
| qwen2.5-0.5b-instruct | gpu-fp16-none-sdpa | 32 | 128 | 1 | 10 | 6828 / 7170 | 0.937 [0.882, 0.983] | 8/10 | 0.0787 | no difference detected |
| qwen2.5-0.5b-instruct | gpu-fp16-none-sdpa | 32 | 128 | 4 | 10 | 7383 / 8917 | 0.873 [0.788, 0.959] | 7/10 | 0.0787 | no difference detected |
| qwen2.5-0.5b-instruct | gpu-fp16-none-sdpa | 32 | 32 | 1 | 10 | 1806 / 2030 | 0.915 [0.887, 0.939] | 10/10 | 0.0172 | cache faster |
| qwen2.5-0.5b-instruct | gpu-fp16-none-sdpa | 32 | 32 | 4 | 10 | 1645 / 1948 | 0.941 [0.883, 0.992] | 8/10 | 0.0787 | no difference detected |
| qwen2.5-0.5b-instruct | gpu-fp16-none-sdpa | 512 | 128 | 1 | 10 | 7334 / 13106 | 0.552 [0.499, 0.603] | 10/10 | 0.0172 | cache faster |
| qwen2.5-0.5b-instruct | gpu-fp16-none-sdpa | 512 | 128 | 4 | 10 | 6925 / 45335 | 0.159 [0.136, 0.184] | 10/10 | 0.0172 | cache faster |
| qwen2.5-0.5b-instruct | gpu-fp16-none-sdpa | 512 | 32 | 1 | 10 | 1771 / 3103 | 0.595 [0.526, 0.677] | 10/10 | 0.0172 | cache faster |
| qwen2.5-0.5b-instruct | gpu-fp16-none-sdpa | 512 | 32 | 4 | 10 | 2148 / 10317 | 0.196 [0.174, 0.218] | 10/10 | 0.0172 | cache faster |
| qwen2.5-1.5b-instruct | gpu-fp16-nf4-sdpa | 32 | 128 | 1 | 10 | 8365 / 10192 | 0.814 [0.799, 0.829] | 10/10 | 0.0172 | cache faster |
| qwen2.5-1.5b-instruct | gpu-fp16-nf4-sdpa | 32 | 128 | 4 | 10 | 8178 / 19507 | 0.339 [0.210, 0.438] | 10/10 | 0.0172 | cache faster |
| qwen2.5-1.5b-instruct | gpu-fp16-nf4-sdpa | 32 | 32 | 1 | 10 | 2158 / 2520 | 0.836 [0.805, 0.868] | 10/10 | 0.0172 | cache faster |
| qwen2.5-1.5b-instruct | gpu-fp16-nf4-sdpa | 32 | 32 | 4 | 10 | 1996 / 3098 | 0.648 [0.634, 0.661] | 10/10 | 0.0172 | cache faster |
| qwen2.5-1.5b-instruct | gpu-fp16-nf4-sdpa | 512 | 128 | 1 | 10 | 8712 / 29440 | 0.292 [0.284, 0.299] | 10/10 | 0.0172 | cache faster |
| qwen2.5-1.5b-instruct | gpu-fp16-nf4-sdpa | 512 | 128 | 4 | 10 | 8741 / 100442 | 0.086 [0.084, 0.088] | 10/10 | 0.0172 | cache faster |
| qwen2.5-1.5b-instruct | gpu-fp16-nf4-sdpa | 512 | 32 | 1 | 10 | 2375 / 7095 | 0.330 [0.317, 0.344] | 10/10 | 0.0172 | cache faster |
| qwen2.5-1.5b-instruct | gpu-fp16-nf4-sdpa | 512 | 32 | 4 | 10 | 2523 / 23068 | 0.109 [0.103, 0.116] | 10/10 | 0.0172 | cache faster |
