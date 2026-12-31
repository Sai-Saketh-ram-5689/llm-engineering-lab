# Session handoff (updated 2026-12-24)

Repo: `c:\Users\gvsak\ai-engineering-portfolio\llm-engineering-lab`. Local commits only; never push, rewrite history or add AI trailers.
Tests: `uv run python scripts/run_tests.py --tag <tag>` (281, OK, 1 skipped GPU test) and `uv run python scripts/run_tests_ci_profile.py --tag <tag>` (281, OK, 2 skipped, GPU and optional libraries blocked as in CI).
Rules: one GPU benchmark at a time (exclusive lock `results/.benchlock`), AC power required, keep >= 10 GiB free disk, no paid services, no extra model batches, do not touch OS/NVIDIA settings, never delete evidence.

## State

| Phase | State |
|---|---|
| 2B batch scaling | complete, 540 trials, registered analysis done |
| 2C oversubscription | complete (`...2c_72b785`), H-C1 holds |
| 2E KV cache | complete both configs, 80/80 pairs each; supplementary interruption analysis done; `e0e8a1`, `64e827` quarantined |
| 2D-F timing | complete (`20261221T191750Z`), H-D1..H-D4 supported |
| **2D-F numerics (H-D5)** | **untested** — collection never ran (missing BoolQ train split, now fetched). GPU stage pending |
| 2H host scheduling | complete. Registered session `20261223T191727Z` (16/16 blocks, 1184 trials, agent idle). `20261223T175208Z` annotated exploratory, `20261222T012729Z` interrupted — both preserved. Calibration unreliable: placement coefficients not interpreted |
| Batch 1 models | downloaded at pinned revisions, smoke tests pass: qwen3-0.6b, smollm2-360m-instruct, qwen3-1.7b |
| Phase 3 prep | **ready**: eval deps installed (lockfile unchanged), 6 dataset splits fetched, pools frozen and structurally verified, IFEval port at 100% agreement with the vendored reference |
| Phase 3 pilots | 0 of 7 run; all 7 failed on 2026-12-23 from one pool-glob defect, now fixed |
| Phase 3 confirmatory, Phase 4 | not started, by instruction. The 300-item confirmatory pools are untouched |

Audit of the overnight run and every fix: `docs/integrity/2026-12-24_overnight_run_audit.md`.
IFEval reference finding: `docs/integrity/2026-12-24_ifeval_reference_nondeterminism.md`.
Generated status: `docs/overnight_checkpoint.md` (`uv run python scripts/write_overnight_checkpoint.py`).

## Dependency-ordered execution plan for the next overnight run

Every prep stage is already verified and will be skipped on resume. What remains, in dependency order:

| # | Stage | GPU | Estimate | Blocked until |
|---|---|---|---|---|
| 1 | `numerics_2df` (collect) | yes | 70 min | — (`fetch_datasets`, `freeze_pools` verified) |
| 2 | `numerics_2df_analyse` | no | 5 min | 1 succeeds |
| 3 | `pilot_qwen2.5-0.5b-instruct_none` | yes | 30 min | — (`freeze_pools`, `ifeval_reference` verified) |
| 4 | `pilot_smollm2-360m-instruct_none` | yes | 25 min | — |
| 5 | `pilot_qwen3-0.6b_none_think-off` | yes | 35 min | — |
| 6 | `pilot_qwen2.5-1.5b-instruct_nf4` | yes | 45 min | — |
| 7 | `pilot_qwen3-1.7b_nf4_think-off` | yes | 50 min | — |
| 8 | `pilot_qwen3-0.6b_none_think-on` | yes | 60 min | — |
| 9 | `pilot_qwen3-1.7b_nf4_think-on` | yes | 75 min | — |
| 10 | `reports` | no | 10 min | re-runs automatically once 1-9 produce newer evidence |

Total 6.6 h of estimates, 6.5 h of it holding the GPU lock, plus cooling gaps. These are the registered
budgets, not measured durations: no pilot has completed on this host. Stages 3-9 are independent of each
other, so a failure in one does not block the rest; stage 2 is blocked by stage 1.

An 8-hour window (23:00 -> 07:00 IST) does not fit all ten stages. The driver starts no stage whose
estimate would run past the deadline and logs `stage_skipped_deadline`, so the order above is also the
priority order. A second night finishes whatever is skipped — verified stages are skipped on resume.

## Prepared detached command (not launched)

Set the deadline to the real stop time in **UTC** (07:00 IST = 01:30 UTC the same day).

```powershell
cd C:\Users\gvsak\ai-engineering-portfolio\llm-engineering-lab
$s = Get-Date -f yyyyMMddTHHmmss
Start-Process uv -ArgumentList 'run','python','scripts/overnight_driver.py','--deadline','2026-12-25T01:30Z' `
  -RedirectStandardOutput logs\overnight_$s.out.log -RedirectStandardError logs\overnight_$s.err.log -WindowStyle Hidden
```

Validated before handover: `--deadline` parses both `2026-12-25T01:30Z` and `+480`; a deadline already
passed is refused with exit 2 before any lock is taken; every stage name resolves and every verifier runs
without raising; the 11 completed prep stages report VERIFIED and the 9 outstanding ones report pending.

Check progress:

```powershell
Get-Content results\runs\overnight_log.jsonl -Tail 20
Get-Content docs\overnight_checkpoint.md
```

Safe stop: `Stop-Process -Id <pid>`. The OS releases the lock on process death, so there is no stale lock;
partial raw records stay on disk and the next run resumes from the stage markers.

## Guarantees in the driver (rewritten 2026-12-24)

* `Stage.requires` — a stage with an unverified prerequisite is logged `stage_blocked` and never runs.
* Verifiers in `llmlab.overnight_verify` check observations, not file existence: matrix coverage for the
  numerics, per-dataset valid record counts for a pilot, `passed` for the IFEval comparison, `all_ok` for
  pool verification, figure freshness for the report.
* A non-zero exit fails a stage unless it declares `allow_nonzero_exit`.
* `--deadline` is required and must leave at least 10 minutes.
* One instance only (`overnight` lock); one GPU workload at a time (`benchmark` lock); AC, temperature and
  disk guards before every GPU stage; append-only log; nothing deleted.

## Next steps

1. Run the command above when the laptop is free overnight.
2. Morning: read `docs/overnight_checkpoint.md`, then `results/runs/overnight_log.jsonl` for any
   `stage_failed` / `stage_blocked`.
3. Only once H-D5 and the pilots are measured: consolidated per-phase reports, then pre-registration of
   the Phase 3 confirmatory comparison. The confirmatory pools stay reserved until that protocol is
   committed.

---

## Launch of 2026-12-30 (overnight run to 2026-12-31T02:00Z)

Launched at 2026-12-30T17:21:15Z. Launcher `uv` PID 24680, driver PID 37196,
launch id `20261230T172115Z`, overnight lock held by 37196.

Stage ledger at launch: 20 stages, 11 skipped as already verified
(verify_phase2, tests_cpu, tests_gpu, mon_2H_clean, an_2H_clean, deps_evals,
tests_after_deps, fetch_datasets, freeze_pools, ifeval_reference), 9 pending:

| stage | estimate |
|---|---|
| numerics_2df | 70 min |
| numerics_2df_analyse | 5 min |
| pilot_qwen2.5-0.5b-instruct_none | 30 min |
| pilot_smollm2-360m-instruct_none | 25 min |
| pilot_qwen3-0.6b_none_think-off | 35 min |
| pilot_qwen2.5-1.5b-instruct_nf4 | 45 min |
| pilot_qwen3-1.7b_nf4_think-off | 50 min |
| pilot_qwen3-0.6b_none_think-on | 60 min |
| pilot_qwen3-1.7b_nf4_think-on | 75 min |
| reports | 10 min |

405 min of work plus eight 5-minute inter-stage cooling gaps, against 8.6 h of
wall clock. A stage whose estimate no longer fits before the deadline is logged
`stage_skipped_deadline` and left for the next session rather than truncated.

Gate history of the first stage: the GPU entered the gate at 65 C, cooled below
the registered 60 C threshold, and the temperature gate passed at 17:27:34Z. The
run is now held by the host-RAM guard added in commit 056232e: `ram_wait`
recorded 1.11 GiB available against the 3.0 GiB requirement, bounded at 45 min
(expiry 2026-12-30T18:12Z). If the host does not free 3 GiB by then, numerics_2df
is marked `gate_failed`, its dependant numerics_2df_analyse is `stage_blocked`,
and each pilot then faces the same guard. **Nothing is lost in that case — but
nothing is measured either.** The host needs OneDrive (2.5 GiB RSS), the browser
windows and the spare editor windows closed for the run to proceed.

Logs: `logs/overnight_20261230T225115.out.log`, `.err.log`,
`results/runs/overnight_log.jsonl` (filter on launch `20261230T172115Z`),
`results/runs/overnight_summary_20261230T172115Z.json`.

---

## Outcome of launch 20261230T172115Z, and the resumable command for the pilots

The driver exited cleanly at 2026-12-30T23:50:23Z, `overnight_end` written, lock released,
summary at `results/runs/overnight_summary_20261230T172115Z.json`.

**Completed:** Phase 2D-F numerical collection (43.9 min of real work; 176 teacher-forced,
144 greedy, 2610 downstream records over 14 cells), its analysis (H-D5 *equivalent* on both
downstream tasks), and the consolidated figures. Commits `88a82c0`, `62fa1f9`, `6540f60`.

**Outstanding: all seven Phase 3 pilots.** None started. Each was refused by the host-RAM
guard; the seventh reached `stop_low_ram` at 23:50:13Z with 0.95 GiB free and never launched.
The seven directories under `results/evals/pilot/` are the 2026-12-23 failures (no
`summary.json`) and are not evidence of a completed run. `overnight_verify.pilot_ok` returns
False for all seven configurations.

Not relaunched on 2026-12-31: at 00:23:40Z free RAM was 2.15 GiB against the unchanged 3.0 GiB
floor, and 96 minutes remained before the 02:00Z deadline — enough for two of the seven pilots
had memory been free, and for none of them as the host stood.

### Exact resumable command

The host needs 3 GiB free before a GPU stage starts. OneDrive, the browser windows and the
spare editor windows are the practical difference on this machine; nothing in the driver will
ever signal them, and no memory-compression or page-file setting is touched.

```powershell
cd C:\Users\gvsak\ai-engineering-portfolio\llm-engineering-lab
$s = Get-Date -f yyyyMMddTHHmmss
$p = Start-Process uv -ArgumentList 'run','python','scripts/overnight_driver.py','--deadline','+480' `
     -RedirectStandardOutput "logs\overnight_$s.out.log" `
     -RedirectStandardError  "logs\overnight_$s.err.log" `
     -WindowStyle Hidden -PassThru
"PID $($p.Id)  stamp $s"
```

`--deadline +480` is eight hours from launch, so the command is correct whenever it is run.
The driver rebuilds its own stage list, skips the thirteen stages already verified on
evidence, and attempts only the seven pilots and the figures that depend on them. Budget:
320 minutes of pilots plus six 5-minute cooling gaps, about 5 h 50 m, inside eight hours.

Nothing about the protocol changes between sessions: the frozen 50-item pilot pools, the
300-item confirmatory reservation, the registered 60 C start threshold, the AC and 10 GiB
disk guards, the 3 GiB RAM floor and the single-GPU-workload lock all carry over untouched.
