# Context Length Scaling Analysis

## Objective

Evaluate the impact of input sequence length on LLM inference latency, decode throughput and GPU memory consumption.

## Experimental Setup

- Model: Qwen2.5-0.5B-Instruct
- Hardware: NVIDIA RTX 3050 Laptop GPU, 4 GiB
- Precision: FP16
- Attention implementation: SDPA
- KV cache: Enabled
- Batch size: 1
- Input lengths: 128–4096 tokens
- Output length: 64 tokens
- Repetitions: 3
- Random seed: 42
- Total measured experiments: 27

## Key Findings

- All 27 experiments completed successfully.
- Total generated tokens: 1728.
- Increasing input length from 128 to 4096 tokens increased mean TTFT from 73.02 ms to 3104.93 ms.
- Mean TTFT increased by approximately 42.52x.
- Peak allocated VRAM increased from 966.27 MiB to 3176.50 MiB.
- Maximum reserved VRAM reached 3774 MiB.
- At 4096 input tokens, theoretical input KV cache storage was 48 MiB, while additional peak allocated memory was 2217.15 MiB.
- Peak allocated memory was identical across repetitions at each context length.
- Decode throughput did not exhibit a consistent monotonic decline.

## Engineering Challenges

An earlier benchmark encountered a CUDA out-of-memory error. The exception handler was improved to recognize accelerator memory errors, preserve partial results and attempt recovery.

An ascending validation experiment was subsequently completed before the randomized full benchmark.

## Limitations

- Single model and GPU configuration.
- Three repetitions per context length.
- Synthetic repeated input sequences.
- Underlying SDPA kernel was not identified.
- GPU runtime variability remains a potential confounding factor.
- No synchronized hardware telemetry during this experiment.
- Maximum supported context length was not established.

## Conclusion

Increasing input context length substantially increases first-token latency and peak GPU memory requirements. The measured additional memory exhibits nonlinear growth beyond theoretical KV cache storage.

These findings highlight the importance of context budgeting, efficient attention implementations and retrieval optimization in production LLM systems.