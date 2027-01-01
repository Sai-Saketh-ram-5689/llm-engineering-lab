# Research Roadmap

Phases are ordered by dependency, not by the numbering in the original brief. Each phase ends with tests, a small validation run, verified outputs, updated docs and an update to `RESEARCH_PROGRESS.md`. Anything needing a download over ~1 GB, a paid service, or external publication is marked **[approval]**.

## Dependency graph

```text
P0 audit ─► P1 registry/loader ─► P2 performance ─┬─► P5 quantization ◄─┐
            P15 tracking (core) ─┘                │                     │
            P14 statistics (core) ────────────────┤                     │
                                                  └─► P6 long context   │
P3 reasoning eval (needs datasets lib) ───────────┬──────────────────────┘
                                                  ├─► P4 factuality ─► P7 RAG ─► P8 agents
                                                  ├─► P9 coding (needs sandbox)
                                                  ├─► P12 robustness
                                                  ├─► P10 multilingual (needs human-verified items)
                                                  └─► P11 fine-tuning (needs P3 for retention checks)
P13 engines (llama.cpp/Ollama/ONNX; needs P2 + P3 for matched comparisons)
P16 dashboard (reads run directories; any time after P2)
P17 documentation/paper (continuous; conclusions only after confirmatory runs)
```

## Stages

### Stage A: Foundations (done in this iteration)
* P0 audit, protocol, constraints, questions. **Done.**
* P1 registry (19 Hub-verified models), loader (GPU/CPU/offload, FP32/FP16/BF16, INT8/NF4/NF4-DQ), memory estimator, OOM handling, guarded downloads. **Implemented. GPU paths executed. CPU and offload not yet executed.**
* P2 performance runner with NVML telemetry, energy, cold/warm separation, capacity mode. **Validation and one exploratory run executed.**
* P14/P15 core: gated statistics, append-only tracking, resume, validation. **Implemented and tested.**

### Stage B: Complete the systems characterisation (no new large downloads)
1. Run `capacity_context_qwen25_05b.yaml` (H2.3, sdpa vs eager).
2. Pre-register H2.1, then run the confirmatory batch-scaling experiment.
3. Run `perf_baseline_qwen25.yaml` (2 models × 5 load configs × 3 input lengths × 20 reps). First attempt at Qwen2.5-1.5B in FP16/BF16; an OOM would itself be a recorded result.
4. Exercise the CPU-only and offload paths with the cached 0.5B model.
5. Small downloads **[approval, ~0.3–1.5 GB each]**: SmolLM2-135M/360M, Qwen3-0.6B, to test H1.1 predictively.

### Stage C: Capability evaluation (Phase 3, then Phase 5)
1. Add HF `datasets` explicitly. Verify each dataset's license, pinned Hub revision and official evaluation protocol from the dataset card and original paper before use: GSM8K, ARC-Easy/Challenge, HellaSwag, MMLU, MMLU-Pro, PIQA, BoolQ, Winogrande, BBH, IFEval. (Licenses are not listed here because they have not been verified yet.) **[approval: dataset downloads, mostly < 100 MB]**
2. Adapters with strict and lenient extraction, invalid-answer tracking and raw outputs. Log-likelihood multiple-choice scoring where the official protocol uses it.
3. Phase 5: accuracy × memory × latency × energy Pareto frontiers for the Qwen2.5 pair, then RQ3.

### Stage D: Reliability (Phases 4, 6, 12)
Factuality (TruthfulQA, SQuAD 2.0 unanswerables, HaluEval), needle-in-a-haystack within the measured capacity, robustness perturbations. All are deterministic metrics first. LLM-judge only with human-validated agreement.

### Stage E: Systems around the model (Phases 7, 8, 9)
RAG (BM25 needs no download. Dense retrieval uses the already-cached `all-MiniLM-L6-v2`). Mock tool environment with no side effects. The coding sandbox needs an isolation decision: Docker or WSL2 on Windows is the only acceptable option, and host execution is never allowed. **[approval: Docker/WSL setup]**

### Stage F: Multilingual and fine-tuning (Phases 10, 11)
Telugu/Hindi/Hinglish parallel items require human verification by a fluent speaker. QLoRA on 0.5B/1.5B within 4 GiB, with strict train/val/test separation and contamination checks.

### Stage G: Engines, dashboard, write-up (Phases 13, 16, 17)
llama.cpp/Ollama with GGUF **[approval: separate weight downloads]**, with clear notes on format and tokenizer differences. Streamlit dashboard over run directories **[approval: new dependency]**. Paper draft only after confirmatory results exist.

## Explicitly deferred or excluded

| Item | Reason |
|---|---|
| vLLM | No native Windows support. Needs WSL2 or Linux |
| FP8 | Needs compute capability ≥ 8.9 |
| `torch.compile` / CUDA graphs | Triton unavailable on this Windows install |
| Mistral-7B GPU-only | Does not fit in 4 GiB at any supported precision. Offload only (14.5 GB download) |
| Gated models (Llama 3.2, Gemma 3) | Require license acceptance + HF token by the user |
| Remote inference | Not implemented. Any paid endpoint requires approval |
