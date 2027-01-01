# Audit of the overnight run of 2026-12-23 / 24

Scope: driver launch `20261223T180952Z` (20 stages) and pipeline launch `20261223T175245Z` (16 stages).
Sources: `results/runs/overnight_log.jsonl`, `results/runs/pipeline_log.jsonl`, `logs/overnight_stages/`,
`docs/archive/overnight_checkpoint_20261223T2105Z.md`, and the artifacts each stage wrote.

No evidence was deleted. The failed artifacts are preserved: the overnight copies of
`dataset_fetch.json`, `agreement_synthetic.json` and `phase2_artifacts.json` are archived next to their
regenerated versions (`results/evals/archive/`, `results/evals/ifeval_validation/archive/`,
`results/verification/20261223T191153Z_phase2_artifacts_overnight.json`), the overnight checkpoint is kept
at `docs/archive/overnight_checkpoint_20261223T2105Z.md`, and the empty
`results/confirmatory/phase2d_backends/20261221T191750Z/numerics/numerics_summary.json` is left exactly as
the run wrote it.

## Outcome by stage

The pipeline launch completed: `pipeline_end … status: complete`, with Phase 2H monitoring (66.4 min) and
all three Batch 1 model downloads and smoke tests succeeding. Of the driver's 20 stages, 11 succeeded,
9 failed. The two `pipeline/an_2C` and `pipeline/collect_2DF` failures that the checkpoint lists are from
**2026-12-21**, before launch IDs existed; both were resolved earlier (the 2C `practical` fix and the
guarded 2D-F collection). They are not failures of this run.

## Root causes

### 1. `freeze_pools` — validation defect

`scripts/freeze_pools.py` verified pool sizes by calling `pools.indices(key, pool)` for every pool in
`POOL_SIZES`, including `confirmatory`. `pools.indices` refuses that pool by design
(`PoolError: the confirmatory pool is reserved…`), so the check could never pass for any dataset. The
error was raised per dataset and caught by the script's own `except`, which recorded it as a data problem.

**The pools themselves were correct.** All four manifests had been frozen before the failure, with the
registered sizes (20 / 50 / 300), the registered seed 2026121950 and the fetched revisions. Nothing was
wrong with the data; the verification code was asking the wrong question.

Classification: **validation failure (defect in the verifier, not in the evidence).**

Fix: `pools.verify_structure` validates the frozen manifests directly — sizes, duplicate indices and item
IDs, indices inside the split, a content fingerprint per item, index and content disjointness within and
across datasets, BoolQ passage disjointness against the attention pool, and the recorded seed, seed rule,
split, revision and file checksums. It returns counts and digests for the confirmatory pool and never
calls `indices`, so the reserved pool is verified without being exposed to an evaluation runner.
`pools.indices` still refuses `confirmatory`; `tests/test_pools_structure.py` pins both halves.

### 2. All seven `pilot_*` stages — one shared root cause, a side effect of defect 1

`scripts/freeze_pools.py` wrote its report to `results/evals/samples/pool_verification.json`, inside the
frozen-manifest directory, and `pools.all_entries` globbed every `*.json` there. Every pilot therefore
died in `pools.verify_all` with `KeyError: 'pools'` while loading its items, before any model work:

```
File "src/llmlab/evals/pools.py", line 162, in all_entries
    for pool, items in saved["pools"].items():
KeyError: 'pools'
```

All seven stage logs show the identical traceback. The two NF4 stages had already loaded their checkpoint
shards, so the failure is after model load and before the first generated token. No evaluation item was
consumed; no pilot output exists.

Classification: **downstream dependency failure** (a report file breaking a manifest glob), not a pilot or
model problem.

Fix: `pools.iter_manifests` classifies each file, ignores non-manifests, and raises `PoolError` for a file
that looks like a manifest but has no usable allocation (so a real frozen allocation can never be silently
skipped). The verification report now goes to `results/evals/pool_verification.json`, outside the manifest
directory. The pilot path was then re-verified on the **dev** pool (which exists for debugging): all four
datasets load and adapt, and the confirmatory guard still raises.

A second pilot defect was found while fixing this: the driver matched the thinking mode by looking for
`think-on` in the run directory name, but `pilot.run` names directories with `mode` = `thinking` /
`non_thinking`, so a `thinking=on` pilot could never have verified even after a successful run. The
verifier now reads `run.json`.

### 3. `numerics_2df` — genuine execution failure

```
FileNotFoundError: boolq/train not fetched yet: run `python -m llmlab.evals.data fetch boolq train`
```

`scripts/fetch_datasets.py` fetched only each dataset's *evaluation* split. The Phase 2D-F attention
pool is drawn from BoolQ **train** and ARC-Easy **validation** precisely so that it cannot overlap an
evaluation pool, and `attention_numerics.collect` loads those two splits on its third line. The stage
failed before any GPU work.

Classification: **genuine execution failure, caused by a missing prerequisite** (a dataset split that was
never fetched).

Fix: `scripts/fetch_datasets.py` now fetches both groups and records them separately; `boolq/train`
(9,427 rows, 3.7 MB) and `arc_easy/validation` (570 rows, 86 KB) were fetched at the same pinned
revisions, dry-run first, with the 10 GiB disk floor enforced. The stage is now ready to run on GPU.

### 4. `numerics_2df_analyse` — reporting defect, and a mislabelled commit

This stage ran **after** its collection stage had failed, because the driver had no dependency graph. The
analysis code itself was honest — it wrote `stages_complete: false`, `H-D5: {"status": "numerics
incomplete"}` and `n_prompts: 0` for all six greedy cells — but the driver's verifier only checked that
the JSON parsed, so an empty analysis of an empty collection was recorded as `stage_done` and committed as

```
865504f data(2D-F): registered numerical agreement and downstream accuracy
```

That commit message describes data that does not exist. **Git history is not rewritten** (the existing
provenance is preserved by instruction); this entry is the correction of record. The numerics directory
contains only `numerics_summary.json` and no `teacher_forced.jsonl`, `greedy.jsonl`, `downstream.jsonl` or
`stage_*.done` marker.

The same commit also carried `results/evals/samples/pool_verification.json` into history — the *failed*
pool report from defect 1 — because that stage's commit paths include `results/evals/samples`. The file is
left in place as evidence of the failed run; the corrected report is written to
`results/evals/pool_verification.json`, outside the manifest directory, and `pools.iter_manifests` ignores
both.

The checkpoint generator then compounded it, reporting "2D-F numerical agreement (H-D5): collected" on the
strength of the file's existence.

Classification: **reporting defect** (existence accepted as evidence) on top of defect 3.

Fix: `llmlab.overnight_verify.numerics_collection_ok` requires the three stage markers and every
(arm, length) cell of the registered matrix; `numerics_analysis_ok` requires `stages_complete`, an H-D5
entry with paired observations for both tasks, and non-empty greedy comparisons. The checkpoint generator
now derives the H-D5 status from those verifiers.

**H-D5 status: untested.** Not supported, not unsupported, not incomplete — no observation exists. Per the
registered protocol (§6, and §"The study needs both parts complete before H-D5 is evaluated"), it cannot
be evaluated until the collection runs.

### 5. `ifeval_reference` — a real validation failure that the driver reported as a success

The stage exited 1 with `passed: false`, 98.5294% strict and loose agreement over 136 checks and four
disagreement records. The driver logged it as `stage_exit_nonzero_with_valid_outputs` because its verifier
only checked that the key `instruction_level_agreement` was present, and then committed it. A failed
reference comparison was recorded as evaluator readiness.

The underlying cause of the disagreements is a genuine, previously unnoticed property of the reference
evaluator, documented in detail in `docs/integrity/2026-12-24_ifeval_reference_nondeterminism.md`.

Classification: **validation failure, masked by a reporting defect.**

Fix: `overnight_verify.ifeval_agreement_ok` requires `passed is True`; a non-zero exit now fails a stage
unless that stage explicitly declares its exit code unreliable. The port and its comparison suite were
corrected, and agreement is now 100% strict and loose at both levels (see the companion document).

## Driver defects, as a class

| Defect | What it allowed | Fix |
|---|---|---|
| No dependency graph | analysis after failed collection; 7 pilots after failed pool verification | `Stage.requires`; a stage with an unverified prerequisite is logged `stage_blocked` and never runs |
| Existence accepted as evidence | empty numerics summary, empty pilot directories | verifiers in `llmlab.overnight_verify` that check records and matrix coverage |
| Lenient exit handling | `passed: false` counted as acceptance | non-zero exit fails unless `allow_nonzero_exit` is set for that stage |
| Thinking mode read from the directory name | a thinking pilot could never verify | read `run.json` |
| Past deadline silently skips everything | a run with nothing done reports no failures | `--deadline` required, refused if it leaves under 10 minutes |
| Hard-coded pipeline launch ID | not reusable | `--pipeline-launch`, optional |
| Stale checkpoint estimates | "roughly 4 to 6 GPU hours" with no basis | per-stage table derived from the driver's own stage list and verifiers, labelled as estimates |

Regression tests: `tests/test_overnight_driver.py` (29 cases), `tests/test_pools_structure.py` (16),
`tests/test_ifeval_kwargs.py` (15).

## What the overnight run did deliver

* Phase 2H: a clean, complete 64-minute monitoring session `20261223T191727Z` (16/16 blocks, 1,184 trials,
  terminal `session_end`), with the registered analysis, run with no agent active. It reuses the identical
  step-0 calibration (SHA-256 `9d33bb46…`) as the excluded sessions. Calibration remains unreliable on this
  host, so placement coefficients are not interpreted.
* Batch 1 models downloaded at pinned revisions with passing inference smoke tests: qwen3-0.6b
  (`c1899de2`), smollm2-360m-instruct (`a10cc151`), qwen3-1.7b (`70d244cc`).
* Optional evaluation dependencies installed with `uv.lock` and `pyproject.toml` verified unchanged, and
  torch / CUDA / cuDNN unchanged.
* The four evaluation dataset splits fetched at pinned revisions, and the pools frozen correctly.
* 221 tests passing before and after the dependency install.
