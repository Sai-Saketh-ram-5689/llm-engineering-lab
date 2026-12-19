# Code provenance of the confirmatory sequence (2026-12-19)

This file records which code each confirmatory run loaded. It also records what cannot be
reconstructed exactly. Every commit referenced here must be preserved: **do not rewrite, squash or
rebase** these commits, because run manifests refer to them by hash.

## What the run manifests record

Each `results/runs/<run>/manifest.json` stores the `HEAD` commit and a `dirty` flag (any modified or
untracked path). The flag counts untracked `results/` directories, so it is `true` for every session. It
does **not** store the uncommitted diff or source hashes. Uncommitted content loaded by a run therefore
cannot be rebuilt from git alone. It can only be bounded by the edit history below.

Since commit `7b10f5d`, new code paths record this information themselves, through `llmlab.provenance.code_state`:
the 2D-F study, its numerics stages and the pilot runner. The record holds the modified file list, the
hash of the uncommitted diff and the diff text, and the SHA-256 of every loaded `llmlab` module. The Phase
2B, 2C and 2E runner was not changed while the sequence was active.

## Phase 2B sessions

| Session | Manifest created (UTC) | Recorded commit | Tracked files uncommitted at start | Imported by the runner? |
|---|---|---|---|---|
| s1 | 08:43:53 | `3e9de8a` (pre-execution check) | `src/llmlab/evals/ifeval.py`, `tests/test_evals.py` (IFEval work in progress, committed later in `198ecc0`) | To be confirmed by the closure check (expected: no) |
| s2 | 09:06:56 | `52e48ad` | none (the only edit during s2, in `cli.py`, was made after 09:07:08, once the process had loaded its code; committed as `689d5f8`) | n/a |
| s3 | 09:34:43 | `a42315f` | none | n/a |

**Limitation (s1).** The exact contents of the two uncommitted files at 08:43:53 cannot be reproduced.
Only their later committed versions exist. If the closure check confirms that the perf runner never
imports them, this has no effect on the measurements.

**Changes between `3e9de8a` and each session commit, in runner-imported files.**
* `src/llmlab/cli.py`: only `cmd_models_download` changed, in `689d5f8`, which is after s2 started.
  This is in force for s3 and later steps. The function is not called by `perf run`.

`scripts/verify_session_integrity.py` checks this automatically. It hashes the runner's real import
closure, plus configs, `pyproject.toml` and `uv.lock`, at `3e9de8a` and at each session's commit, and
writes `results/confirmatory/session_integrity.json`.

**Result (run 2026-12-19, after the 2C preflight abort, with no timing running).**
* The import closure has 33 files.
* s1 and s2: every closure file is identical to `3e9de8a`.
* s3, and the aborted 2C attempt at `7b10f5d`: the only difference is `src/llmlab/cli.py`, function
  `cmd_models_download` (commit `689d5f8`). `perf run` does not call it, so the code that executed is
  unchanged. The script still marks these runs `registered_implementation_unchanged: false`, because it
  compares whole files. The flag is kept as it is.
* Software versions are identical across all runs.
* Every manifest shows `dirty: true`. For s2 onwards this comes from untracked files: new modules and
  result directories that the runner does not import.
* **Limitation.** The check compares *committed* content. For s1, the uncommitted edits
  (`src/llmlab/evals/ifeval.py`, `tests/test_evals.py`) cannot be reconstructed byte for byte. Neither
  file is in the runner's import closure.

## Later steps

* **2B decode profile:** ran at `7b10f5d`.
* **2C:** the first attempt (`20261219T101150Z_oversub_context_2c_577d3a`) aborted in preflight at
  10:11:53Z, because AC power was disconnected. No trial was measured. The record stays in that run's
  `status.json` history, and a resumed session appends to the same directory.
* **2E runs:** entries will be added from the integrity check output after they run.
