# Model Scaling and Generation Budget Analysis

## Objective

Investigate the effects of model capacity, weight quantization and generation token budgets on local LLM inference performance and response quality.

## Experimental Setup

- GPU: NVIDIA RTX 3050 Laptop GPU, 4 GiB
- Models: Qwen2.5-0.5B-Instruct and Qwen2.5-1.5B-Instruct
- Quantization: NF4 and NF4 with double quantization
- Generation budgets: 128 and 256 tokens
- Decoding: Greedy
- KV cache: Enabled
- Random seed: 42
- Unique prompts: 4
- Repetitions: 3 per prompt per configuration
- Total measured experiments: 60

## Results

| Configuration | Model allocation (MiB) | Aggregate tokens/s |
|---|---:|---:|
| 0.5B NF4 128 | 452.20 | 15.81 |
| 0.5B NF4 256 | 452.20 | 21.55 |
| 1.5B NF4 128 | 1159.59 | 22.57 |
| 1.5B NF4 256 | 1159.59 | 22.60 |
| 1.5B NF4 Double 256 | 1101.68 | 16.06 |

## Key Findings

- All 60 inference experiments completed successfully.
- Total generated tokens: 10,431.
- Total measured generation time: 539.06 seconds.
- Double quantization reduced 1.5B model allocation by 57.91 MiB.
- All repeated responses were identical within each configuration and prompt.
- Increasing the generation budget did not improve strict task completion.
- The larger model demonstrated improved instruction following on the knowledge prompt.
- Technical hallucinations and mathematical reasoning failures persisted across configurations.
- All configurations reached the generation limit for three of four prompts.

## Limitations

- Only four unique evaluation prompts.
- Three repetitions per configuration and prompt.
- No synchronized GPU telemetry.
- Separate configuration execution sessions.
- Unequal generated response lengths.
- Manual exploratory quality assessment.
- FP16 compatibility for the 1.5B model remains unverified.

## Conclusion

Quantization enables inference with larger language models on memory-constrained consumer GPUs. However, increasing model capacity and generation budgets does not necessarily resolve factual hallucinations or reasoning failures.

Qwen2.5-1.5B-Instruct with NF4 provided a favorable measured memory-throughput trade-off for the tested workload. A larger structured evaluation dataset is required to assess model quality more reliably.