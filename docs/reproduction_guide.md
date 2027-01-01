# Reproduction guide

## 1. Environment

* Windows 11, an NVIDIA GPU with a recent driver (results were recorded with 610.91), and
  [uv](https://docs.astral.sh/uv/) 0.10 or later.
* `uv sync` installs the locked environment (Python 3.12, torch 2.11.0+cu128 from the PyTorch index,
  transformers 4.57.6, bitsandbytes 0.50.2, nvidia-ml-py and the others listed in `uv.lock`).
* Check: `uv run llmlab env` and `uv run llmlab preflight --init-cuda`.
* Record what cannot be detected (see `docs/environment_capture.md`), for example
  `--manual nvidia_sysmem_fallback_policy="driver default"`.

## 2. Tests

```powershell
$env:PYTHONPATH = "src"; uv run python -m unittest discover -s tests    # CPU tests (GPU test skipped)
$env:LLMLAB_RUN_GPU_TESTS = "1"; uv run python -m unittest tests.test_integration_perf
uv run llmlab history verify                                               # historical checksums
```

## 3. Models

Models are pinned by commit SHA in `configs/models.yaml`. To download one:
`uv run llmlab models download <key>` (dry run: shows size and free disk) and then add `--yes`.
Gated models need licence acceptance on the Hub and a local token. Tokens are never written to the repository.

## 4. Experiments

Run one GPU experiment at a time, on AC power, with other GPU applications closed.

| Phase | Command | Analysis |
|---|---|---|
| 2 validation | `uv run llmlab perf run --config configs/experiments/perf_validation.yaml` | `uv run llmlab summarize <run_dir>` |
| 2B confirmatory | `uv run llmlab perf run --config configs/experiments/confirm_batch_scaling_s1.yaml`, then `_s2` and `_s3` (≥ 10 min apart; GPU ≤ 60 °C at start) | `uv run python -m llmlab.confirmatory.batch_scaling` |
| 2B profiling | `uv run python -m llmlab.diagnostics.decode_profile --out results/diagnostics/phase2b_profile_<UTC stamp>` | output JSON |
| 2C | `uv run llmlab perf run --config configs/experiments/oversub_context_2c.yaml` | `uv run python -m llmlab.confirmatory.capacity <run_dir>` |
| 2D | `uv run python -m llmlab.diagnostics.attention_probe --out <dir> --raw-lengths 1024,2048,4096,8192` and the same with `--extras-only --model-lengths 512,2048,4096` | `uv run python -m llmlab.diagnostics.attention_report <dir>` |
| 2E | `uv run llmlab perf run --config configs/experiments/kv_cache_2e_05b_fp16.yaml` and `..._15b_nf4.yaml` | `uv run python -m llmlab.confirmatory.kv_cache <run_dir_1> <run_dir_2>` |

Interrupted runs continue with `--resume <run_dir>`. Completed trials are never repeated; trials
that errored are retried. Every run directory contains the manifest (config, its hash, environment
and git state), append-only `trials.jsonl`, `telemetry.csv`, `status.json`, `run.log` and `derived/`.

## 5. What to expect to differ

Absolute latencies depend on the CPU, the power mode and the driver. Memory values for the same
software versions are deterministic and should reproduce to within about 1 MiB (the Phase 2 capacity
run reproduced the legacy 2,217.2 MiB exactly). The Phase 2D mechanism depends on the PyTorch build
(FlashAttention availability) and on the Transformers version.
