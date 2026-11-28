# GPU Performance Analysis

## Experimental Environment

- GPU: NVIDIA GeForce RTX 3050 Laptop GPU (4 GiB)
- Model: Qwen2.5-0.5B-Instruct
- Parameters: 494,032,768
- Precision: FP16
- Decoding: Greedy
- Experiments: 20
- Random seed: 42
- GPU telemetry sampling interval: Approximately 1 second

## Research Objective

Investigate runtime performance instability during local autoregressive LLM inference.

## Key Findings

- Inference throughput varied between 7.23 and 29.10 tokens per second.
- During the degraded performance phase, mean GPU graphics frequency decreased from approximately 1,037 MHz to 397 MHz.
- Mean inference throughput decreased by approximately 64.7%.
- Device-wide GPU memory usage remained constant at 1,107 MiB during measured inference.
- Maximum recorded GPU temperature was 63°C.
- Performance recovered without restarting the model.

## Correlation Analysis

Pearson correlation with inference throughput:

| Metric | Correlation |
|---|---:|
| GPU power consumption | 0.967 |
| Graphics clock | 0.916 |
| Memory clock | 0.636 |
| GPU utilization | 0.459 |
| GPU temperature | -0.225 |

## Conclusion

Inference throughput was strongly associated with GPU graphics frequency and power consumption. The measurements suggest that dynamic hardware operating conditions contributed to performance instability.

The underlying cause of the clock and power fluctuations remains unverified.

## Limitations

- Single GPU and model configuration.
- Twenty experiments in the profiled session.
- Four unique prompts.
- Approximately one-second telemetry resolution.
- CPU utilization and temperature were not recorded.
- GPU clock-event reasons were not recorded.
- Observational correlations do not establish causality.

## Future Work

- Controlled power-management experiments.
- KV cache performance evaluation.
- Time-to-first-token measurement.
- Context-length scaling.
- Quantization and model-size comparisons.