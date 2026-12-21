# Experimental integrity report: Phase 2E concurrent launch (2026-12-21)

Status: incident documented; contaminated runs quarantined; Phase 2E restarted under the registered recovery protocol.
No registered hypothesis, sample size or analysis rule was changed.

## 1. Timeline (UTC, from `results/runs/sequence_log.jsonl` and each `run.log`)

| Time | Event |
|---|---|
| 16:31:50 | Sequence launched for 2C and 2E. |
| 17:07:54 | 2C finished (exit 0): run `20261221T163201Z_oversub_context_2c_72b785`, `completed`. |
| 17:12:55 | 2E (0.5B FP16) started: run `…171306Z…_723a5a`. |
| 17:24:42 | AC power lost; the runner stopped the session (exit 6). Run status `aborted_preflight`. |
| 17:46:47 | A new sequence was launched, creating `…174655Z…_e0e8a1`. |
| 17:47:25 | A second identical sequence was launched while the first was running, creating `…174730Z…_64e827`. |
| ~17:48+ | Both overlapping processes were terminated by hand. Neither run was finalized (status `running`). |

## 2. Audit of the three directories (read-only; SHA-256 of every file in `2e_incident_original_hashes.json`, committed as `05b81d6` before any change)

| Run | Records | Unparsable lines | Duplicate trial keys | Measured | Final status | Torn last line |
|---|---|---|---|---|---|---|
| `723a5a` (AC-interrupted) | 79 | 0 | 0 | 57 success | `aborted_preflight` | no |
| `e0e8a1` (overlap) | 36 | 0 | 0 | 14 success | `running` (killed) | no |
| `64e827` (overlap) | 28 | 0 | 0 | 6 success, 1 warm-up `timeout` | `running` (killed) | no |

All JSON files parse. Within each directory there are no duplicate trials. Across the two overlapping runs the same
(config, trial) pairs were measured twice, each while the other process was using the GPU, so every measurement in them is
a contention measurement. `64e827` also shows a warm-up timeout, which is consistent with contention. The
two overlapping runs additionally lack `telemetry.csv` and `derived/`.

## 3. Decisions

1. **`e0e8a1` and `64e827` are excluded from confirmatory analysis and from resumption.** Reason: their timing was
   taken while a second identical benchmark competed for the same GPU, GPU memory and CPU. Their records are kept unchanged
   as evidence. They are listed in `results/runs/quarantine.json` (outside the run directories, so no evidence file
   is modified). Code now refuses them: `RunStore.open` (resume), `run_confirmatory_sequence.run_dir_for`
   (selection), and `confirmatory.kv_cache.load_measured` (analysis).
2. **`723a5a` is assessed separately and kept.** It ended at 17:24:44, 22 minutes before the first overlapping launch, so
   it is not affected by the overlap. Its 57 measured trials were taken in one uninterrupted session under the registered
   guards. The registered recovery rule (`phase2e_kv_cache.md` §6: fixed n, no interim decisions, interrupted runs resumed with
   `--resume`) applies: the run is resumed in place, so its existing records stay and only the missing trials are added. After the
   resume, the original file contents must remain an unchanged prefix of the new `trials.jsonl`; this is checked against
   the committed hashes.
3. **The resume joins two sessions** (before and after the AC loss, with at least 22 minutes of gap and a cold restart).
   Session identity is recorded in `status.json` (`sessions`), so a session effect can be examined in analysis;
   the registered analysis is not changed.

## 4. Causes and fixes

* **No guard against two benchmarks.** Fixed by `src/llmlab/benchlock.py`: an OS-level exclusive lock (released by the
  operating system when the owner dies, so no stale lock), taken by the sequence runner, `llmlab perf run`, the decode
  profile, 2D-F collection and 2H calibrate/monitor. Runner children pass because they carry the owner's token and the
  owner is their ancestor. A second launch exits with code 7 and names the active owner.
* **The runner could not find existing runs.** `run_dir_for` read `manifest["name"]`, but the name is stored in
  `manifest["config"]["name"]` (the same cause as 2B deviation D1). So no earlier run was ever found: every launch created a new
  directory instead of resuming, and `skip_completed` could not trigger. This is why the 17:46 launches created new
  directories, and why the interrupted run `723a5a` would not have been resumed. Phase 2C was not harmed: its
  first attempt had no trials and the later run completed in a single session. Fixed with a fallback to `config.name`.
* Tests: `tests/test_benchlock.py` (8 tests: blocked second launch, unrelated token cannot bypass, child permitted,
  release and re-acquire, killed owner leaves no stale lock, resume keeps original bytes as a prefix, quarantine blocks
  resume and analysis, runner never selects a quarantined run). Full suite: 197 run, OK, 1 skipped (opt-in GPU test).

## 5. Phases 2B and 2C

Not repeated. 2B: three sessions, each with 214 records (180 measured trials each, 540 in total), unchanged in Git. 2C: run
`72b785` is `completed` with 125 records; the aborted attempt `577d3a` (0 trials, AC lost at pre-flight) is preserved.
