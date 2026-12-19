# Experimental Protocol

This protocol applies to every experiment run through `llmlab`. Legacy results (commit 503d446) predate it. Section 9 lists where they differ.

## 1. Experiment classes

| Class | Purpose | Requirements |
|---|---|---|
| **Validation** | Check that code and recording work end to end | Small grid. Results are never interpreted as findings. |
| **Exploratory** | Generate hypotheses | Any design. Findings are labelled *exploratory*. No significance claims. |
| **Confirmatory** | Test a pre-registered hypothesis | The hypothesis, primary metric, analysis, sample size and exclusion rules are written in `research_questions.md` **before** the run, and the config is committed first. Data from exploratory runs is not reused. |

## 2. Units and identifiers

* **Run**: one directory `results/runs/<UTC>_<name>_<id>/` with an immutable `manifest.json` (config, config hash, hardware, software, git commit).
* **Group**: one model + one load configuration, loaded once.
* **Trial**: one `generate()` call for one condition and repetition. Its `trial_key` is a hash of (group, condition, repetition), stable across resumes.
* **Record types**: `load`, `cold_probe`, `warmup`, `measured`. Only `measured` records enter the statistics. All types are kept.

## 3. Performance measurement procedure

1. **Plan**: full factorial of `input_tokens × output_tokens × batch_sizes × use_cache` × repetitions. Group order and within-group trial order are shuffled with seeds derived from the config seed. Capacity mode is ascending instead.
2. **Load**: from the local cache only, at the pinned revision. Record load time, allocated/reserved memory, loading peak, footprint, quantized layer counts, actual attention implementation and parameter dtype. `load_index_in_process` distinguishes process-cold loads (index 1) from later ones.
3. **Cold probe**: the first `generate()` after loading, on the smallest condition. Only index-1 probes are process-cold (CUDA/cuBLAS initialisation). Later probes are model-cold only.
4. **Warm-up**: `warmup_runs` generations on the same reference condition.
5. **Measured trials**: inputs are exact-length synthetic token sequences (`llmlab.workloads`). `min_new_tokens = max_new_tokens` fixes output length, and every record carries `output_length_ok`. Greedy decoding is the default. Sampling requires an explicit `decoding` block and a per-trial seed.
6. **Timing**: `torch.cuda.synchronize()` → `t0 = perf_counter()` → `generate(streamer=TimingStreamer)` → sync → `t1`. Token timestamps come from the streamer. HF copies each token to the host (`.cpu()`) before calling `put`, which synchronises implicitly.

### Metric definitions

| Metric | Definition |
|---|---|
| TTFT (ms) | first token timestamp − t0 (prefill + first sampling + device-to-host copy). Used as **prefill latency** |
| Decode time (ms) | last token timestamp − first token timestamp |
| TPOT (ms) | decode time / (n_out − 1) |
| ITL (ms) | consecutive token timestamp differences (raw values stored per trial) |
| E2E (ms) | t1 − t0 |
| Prefill tokens/s | input_tokens × batch / TTFT |
| Decode tokens/s | (n_out − 1) × batch / decode time |
| E2E output tokens/s | n_out × batch / E2E |
| Peak allocated / reserved (MiB) | `torch.cuda.max_memory_*` after resetting peak stats at trial start. Includes weights |
| Peak additional (MiB) | peak allocated − allocated at trial start (activations + KV + temporaries) |
| GPU energy (J) | NVML total-energy counter difference over [t0, t1]. Falls back to trapezoidal integration of 100 ms power samples, recorded as `energy_method` |
| Energy per output token (J) | GPU energy / (n_out × batch). GPU board only, excluding CPU and system power |
| GPU util / clock / temp / power | Mean/max of 100 ms NVML samples within [t0, t1]. NVML utilisation is driver-averaged |
| Clock-event reasons | Bitwise OR of NVML reasons during the trial (e.g. `gpu_idle`, `sw_power_cap`, `hw_thermal_slowdown`) |
| CPU util, RSS, system RAM | psutil samples within the trial window |

## 4. Statistics

* Each condition reports n, mean, SD, CV, min, p50, max and a t-based 95% CI of the mean (n ≥ 3).
* **p90 needs n ≥ 10 and p95 needs n ≥ 20.** Below those, the fields are null rather than misleading.
* Percentile bootstrap CI (10,000 resamples, seeded) needs n ≥ 10.
* Pooled ITL percentiles pool tokens across trials. Tokens within a trial are autocorrelated, so pooled ITL describes the distribution only. It is not an independent-sample estimate.
* Paired comparisons (same prompt/condition) use the sign-flip permutation test and report Cohen's d_z. Paired binary outcomes use exact McNemar.
* Multiple confirmatory comparisons use Holm–Bonferroni.
* **Sample-size guidance**: about 20 repetitions per cell for latency (gives p95 and bootstrap). For accuracy comparisons, size from the expected discordance (McNemar), stated per hypothesis.

## 5. Failure handling

* OOM during load or generation is recorded with `status = "oom"`, `phase` and the error text. It counts as a completed observation and is not retried on resume.
* Other exceptions are recorded with `status = "error"` and a traceback. They are retried on resume. A group is abandoned after 3 consecutive errors (configurable).
* Capacity mode stops a group at its first OOM. The largest successful setting is the capacity result.
* Nothing is deleted. Exclusions in an analysis must be listed with reasons in the analysis document.

## 6. Data management

* Raw files (`manifest.json`, `trials.jsonl`, `telemetry.csv`) are append-only and fsynced per record. The manifest is created in exclusive mode.
* `derived/` (summary.json, summary.csv, validation.json) is regenerable with `llmlab summarize <run_dir>`.
* Resume (`--resume <run_dir>`) refuses to continue if the config hash changed. Each session's git commit and software versions are logged in `status.json`, with drift flagged.
* Automatic validation checks plan completeness, duplicates, output-length enforcement, TTFT ≤ E2E, positive TPOT and ITL counts.
* Historical evidence is protected by `results/HISTORICAL_CHECKSUMS.sha256` (checked by the test suite).
* Generated datasets will live under `datasets/generated/`, separate from established benchmarks, each with a dataset card.

## 7. Environment controls

See [hardware_constraints.md §6](hardware_constraints.md). Manifests capture hardware/software/git automatically. Windows power mode and other applications must be logged manually.

## 8. Quality evaluation (Phases 3+)

Rules for the evaluation phases (to be implemented):

* Store raw generations, the extracted answer, extraction status (valid/invalid) and the score per item.
* Report strict and documented-lenient extraction separately. Never replace one with the other.
* Record dataset revision and content hash. Document every departure from the official protocol (prompt format, shot selection, extraction).
* Keep human labels, automated metrics and LLM-judge labels in separate columns and files. Validate judges against human-reviewed samples before use.

## 9. Departures in legacy results

| Legacy practice | Protocol requirement |
|---|---|
| Fixed output filenames (one run overwritten) | Unique append-only run directories |
| n = 3–5 per cell, p95 from n = 5 | Gated percentiles and CIs |
| Chat-formatted prompts with variable output length (25% early stop) | Exact-length synthetic input, enforced output length |
| No environment, revision or commit capture | Manifest per run |
| Telemetry via external `nvidia-smi` at 1 s, script lost | Built-in NVML at 100 ms with clock-event reasons and energy |
| Cold start not separated | Load, cold-probe and warm-up records |
