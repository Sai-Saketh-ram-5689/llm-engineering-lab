# LLM Quantization Performance Analysis

## Objective

Investigate the memory, inference performance and response quality trade-offs of FP16, INT8, NF4 and NF4 with double quantization.

## Experimental Setup

- Model: Qwen2.5-0.5B-Instruct
- GPU: NVIDIA RTX 3050 Laptop GPU, 4 GiB
- PyTorch: 2.11.0+cu128
- Transformers: 4.57.6
- BitsAndBytes: 0.50.2
- CUDA: 12.8
- Batch size: 1
- Maximum output tokens: 128
- KV cache: Enabled
- Decoding: Greedy
- Prompt categories: Knowledge, technical, coding and reasoning
- Repetitions: 3 per prompt per configuration
- Random seed: 42
- Total experiments: 48

## Results

| Configuration | Allocated MiB | Aggregate tokens/s |
|---|---:|---:|
| FP16 | 949.42 | 21.04 |
| INT8 | 602.58 | 6.22 |
| NF4 | 452.20 | 15.18 |
| NF4 + DQ | 436.63 | 14.99 |

## Key Findings

- All 48 measured experiments completed successfully.
- Total generated tokens: 5604.
- NF4 reduced model allocation by approximately 52.37%.
- Double quantization reduced model allocation by approximately 54.01% relative to FP16.
- Double quantization saved an additional 15.57 MiB compared with standard NF4.
- FP16 achieved the highest aggregate generation throughput.
- INT8 achieved the lowest aggregate generation throughput.
- All repeated responses were identical within each configuration and prompt.
- NF4 and NF4 with double quantization generated identical responses for two of four prompts.
- All configurations reached the generation limit for three of four prompts.
- Technical hallucinations occurred across all precision configurations.

## Limitations

- Single model and hardware configuration.
- Only four unique prompts.
- Three repetitions per prompt.
- Fixed configuration execution order.
- Unequal generated response lengths.
- No synchronized GPU telemetry.
- Limited output token budget.
- Manual exploratory quality evaluation.

## Conclusion

Quantization substantially reduces GPU model allocation but does not necessarily improve inference speed. NF4 provided a favorable measured memory-throughput trade-off, while double quantization achieved the lowest memory consumption.

Further experiments with larger models, fixed-length generation and expanded quality evaluation are required before generalizing these findings.