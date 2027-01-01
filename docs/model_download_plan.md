# Model download plan (awaiting approval; nothing downloaded)

Prepared 2026-12-19. Repository IDs, pinned revisions, licenses, gating, architectures and
download sizes were verified against the Hugging Face Hub API (`model_info` with file metadata,
anonymous; no weights downloaded). Every pinned SHA in `configs/models.yaml` still matches the Hub.
Download size counts only the files `llmlab models download` fetches (`*.safetensors`, configs,
tokenizer, license and readme). Free disk at the time of checking: 25.4 GiB (it fluctuated between
16.8 and 25.4 GiB during the day, probably because of the pagefile).

Memory columns are **weights-only estimates** from `llmlab.memory` (validated within 2.5% on the
cached Qwen2.5 models). They exclude activations, the KV cache and the CUDA context (about 0.8 GiB on
this machine; 3.3 GiB of the 4 GiB is free to PyTorch). For gated models the architecture fields are
not public without a token, so their NF4 and INT8 figures are lower bounds.

| Priority | Model (registry key) | Hub ID @ revision | Params | Download | FP16 / INT8 / NF4 weights (MiB) | License | Gated | Transformers 4.57.6 |
|---|---|---|---|---|---|---|---|---|
| 1 | qwen3-0.6b | Qwen/Qwen3-0.6B @ c1899de2 | 0.75 B | 1.42 GiB | 1434 / 865 / 616 | Apache-2.0 | no | Qwen3ForCausalLM ✓ |
| 2 | smollm2-360m-instruct | HuggingFaceTB/SmolLM2-360M-Instruct @ a10cc151 | 0.36 B | 0.68 GiB | 690 / 390 / 259 | Apache-2.0 | no | Llama ✓ |
| 3 | qwen3-1.7b | Qwen/Qwen3-1.7B @ 70d244cc | 2.03 B | 3.80 GiB | 3875 / 2234 / 1516 | Apache-2.0 | no | Qwen3 ✓ |
| 4 | deepseek-r1-distill-qwen-1.5b | deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B @ ad9f0ae0 | 1.78 B | 3.32 GiB | 3390 / 2140 / 1593 | MIT | no | Qwen2 ✓ |
| 5 | smollm2-1.7b-instruct | HuggingFaceTB/SmolLM2-1.7B-Instruct @ 31b70e2e | 1.71 B | 3.19 GiB | 3264 / 1728 / 1056 | Apache-2.0 | no | Llama ✓ |
| 6 | tinyllama-1.1b-chat | TinyLlama/TinyLlama-1.1B-Chat-v1.0 @ fe8a4ea1 | 1.10 B | 2.05 GiB | 2098 / 1174 / 770 | Apache-2.0 | no | Llama ✓ |
| 7 | llama-3.2-1b-instruct | meta-llama/Llama-3.2-1B-Instruct @ 92131767 | 1.24 B | 2.31 GiB | 2357 / ≥1179 / ≥663 | Llama 3.2 Community | **yes** | Llama ✓ |
| 8 | gemma-3-1b-it | google/gemma-3-1b-it @ dcc83ea8 | 1.00 B | 1.90 GiB | 1907 / ≥954 / ≥536 | Gemma terms | **yes** | Gemma3ForCausalLM ✓ |

Total for all eight: 18.7 GiB. **They should not all be downloaded together.** With the 10 GiB
free-space floor enforced by `llmlab models download`, only some of them fit at once.

## Fit on the 4 GiB GPU (3.3 GiB usable)

* FP16 fits with headroom: Qwen3-0.6B, SmolLM2-360M, TinyLlama-1.1B, Gemma-3-1B, Llama-3.2-1B.
* FP16 tight or not fitting: Qwen3-1.7B (3.8 GiB weights, does not fit), DeepSeek-R1-1.5B (3.3 GiB,
  does not fit with a context) and SmolLM2-1.7B (3.2 GiB, borderline). Use NF4 or INT8 for these.
* NF4 and INT8 (bitsandbytes 0.50.2) work for all eight architectures as far as bitsandbytes is
  concerned. Embeddings and the LM head stay in FP16, which matters for the large-vocabulary models
  (Qwen3: 151k tokens, Gemma 3: 262k tokens).

## Compatibility notes and research value

| Model | Notes | Research value |
|---|---|---|
| Qwen3-0.6B / 1.7B | Hybrid thinking mode; the registry sets `enable_thinking: false` in the chat template for non-reasoning evaluations. GQA: Phase 2D (default SDPA → FP32 math) is expected to apply. | Newest same-family successor to Qwen2.5; tests whether lab findings carry across generations; thinking vs no-thinking ablation |
| SmolLM2-360M / 1.7B | Llama architecture, 8k context, small vocabulary (49k) | Very small baseline; a different training-data lineage; the 360M model is the cheapest sanity model |
| TinyLlama-1.1B-Chat | 2048-token context limit; older recipe | Historical baseline; long-context experiments do not apply |
| DeepSeek-R1-Distill-Qwen-1.5B | Reasoning distillation; vendor recommends sampling (T = 0.6, top-p 0.95) and long outputs. Greedy decoding departs from that guidance, which must be reported. | Phase 4 reasoning (GSM8K) against same-size Qwen2.5-1.5B; output-length and cost trade-off |
| Llama-3.2-1B-Instruct | Gated: needs your Hugging Face account to accept the Llama 3.2 licence and a local token (`hf auth login`). The lab never stores or prints the token. | Different family at the same size; widely used reference |
| Gemma-3-1B-IT | Gated (Gemma terms; accept on the Hub). Gemma models are known to be sensitive to FP16 overflow, so BF16 compute is recommended (this GPU supports BF16). Not yet tested here. | Third family; 262k vocabulary stresses the FP16 embedding and LM-head memory under quantization |

## Proposed order and batching

1. **Batch 1 (about 5.9 GiB):** qwen3-0.6b, smollm2-360m-instruct, qwen3-1.7b. Ungated, Apache-2.0, high value.
2. **Batch 2 (about 6.5 GiB):** deepseek-r1-distill-qwen-1.5b, smollm2-1.7b-instruct. Before downloading, delete or move a batch-1 model if free space would drop below 10 GiB.
3. **Batch 3 (about 6.3 GiB, needs your Hub licence acceptance and token):** tinyllama-1.1b-chat, llama-3.2-1b-instruct, gemma-3-1b-it.

Each download goes through `uv run llmlab models download <key>` (dry run first, then `--yes`). That
command shows the size, checks free disk space and fetches only the pinned revision. After each
download: `llmlab models check <key>`, then a 2-trial validation run before any experiment.
