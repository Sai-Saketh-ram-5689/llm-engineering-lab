# Session handoff (updated 2026-12-22)

Repo: `c:\Users\gvsak\ai-engineering-portfolio\llm-engineering-lab`. Local commits only; never push, rewrite history or add AI trailers. Tests: `uv run python -m unittest discover -s tests` (216, OK, 1 skipped GPU test).
Rules: one GPU benchmark at a time (exclusive lock `results/.benchlock`), AC power required, keep >= 10 GiB free disk, no paid services, no extra model batches, do not touch OS/NVIDIA settings, never delete evidence.

## State
| Phase | State |
|---|---|
| 2B batch scaling | complete, 540 trials, registered analysis done |
| 2C oversubscription | complete (`...2c_72b785`); analysis regenerated after fixing the `practical` schema bug (commit 9b31b9d); H-C1 holds |
| 2E KV cache | complete both configs; registered analysis done; supplementary session-interruption analysis done; quarantined runs `e0e8a1`, `64e827` excluded (`results/runs/quarantine.json`) |
| 2D-F timing | complete data: `results/confirmatory/phase2d_backends/20261221T191750Z` (process crashed at exit AFTER `session_end: complete`; see `docs/integrity/2026-12-22_phase2d_exit_crash.md`). Analysis pending (pipeline stage `analyse_2DF`). Numerics/downstream accuracy pending (needs datasets) |
| 2H host scheduling | pending (pipeline stages cal_2H, mon_2H, an_2H). **The agent must make no tool calls while mon_2H runs.** |
| Batch 1 downloads | pending (pipeline stages dl_*); dry runs done earlier |
| Phase 3 | pending: install eval deps, fetch+freeze datasets, IFEval official validation, 2D-F numerics, pilots |

## Pipeline (detached, resumable, output-verified)
`uv run python scripts/run_post_2e_pipeline.py` (log: `results/runs/pipeline_log.jsonl`; per-stage output: `logs/pipeline_stages/`).
Check: `Get-Content results\runs\pipeline_log.jsonl -Tail 6`. Final event `pipeline_end` has `status` complete | complete_with_warnings | complete_with_unresolved_failures; fatal stop writes `pipeline_stopped`.
Relaunch after a stop (verified stages are skipped; use new log names):
`$s=Get-Date -f yyyyMMddTHHmmss; Start-Process uv -ArgumentList 'run','python','scripts/run_post_2e_pipeline.py' -RedirectStandardOutput logs\pipeline_$s.out.log -RedirectStandardError logs\pipeline_$s.err.log -WindowStyle Hidden`
Never start two: the pipeline and benchmark locks refuse it (exit 7).

## Next steps after the pipeline ends
1. Review `pipeline_end`; fix any unresolved stage. 2. Install eval dependencies, fetch/freeze datasets, IFEval validation (`llmlab.evals.ifeval_validate`), numerics (`attention_numerics collect/analyse`), pilots (`llmlab.evals.pilot`).
3. Consolidated reports for 2B, 2C, 2E, 2D-F, 2H; update RESEARCH_PROGRESS.md; commit locally with explicit paths.
