# Phase 2H: interrupted monitoring session (2026-12-22) and clean restart

Partial session: `results/diagnostics/phase2h_host_scheduling/20261222T012729Z` (kept unchanged; SHA-256 in `interrupted_sessions.json`).

## What happened
The pipeline stage `mon_2H` started at 01:32:30Z on 2026-12-22 and was left running. The last record is a trial in block 5 at 01:59:13Z.
Windows logged a power source change at about 02:00:07Z and entered Modern Standby at 02:05:17Z (resumed 08:26 local, 2026-12-22).
The process was killed: block 5 has no `block_end`, and there is no `session_end`. The pipeline log has no end event for that stage either (the whole process tree died).
The agent made no tool calls between 01:32Z and the end of the session (last call 01:29Z, before the monitor started), as the protocol requires.

## Completeness (not inferred from `session_end`)
`monitor_completeness` (new, with tests) requires the whole registered design: 16 blocks started and ended in plan order and condition, `n_trials` equal to each block's trial records,
consecutive trial indices, exactly 3 warm-ups, no `ac_power_lost`, and `session_end` as the last record. It does not accept `session_end` alone, because the monitor writes it in a `finally` block,
also after an AC-power stop.
Result for the partial session: **incomplete**: 5 of 16 blocks ended, 271 trials, no terminal record. It is excluded from the registered analysis (registry `interrupted_sessions.json`; the analysis command also refuses incomplete sessions).
Its 5 completed blocks are not combined with any new data: the registered design is a seeded permutation of 4 conditions per round over one continuous 64-minute session.

## Restart
* Step-0 calibration is reused unchanged (copied with its SHA-256 into the new session directory; `calibration_source.json`). It has `reliable: false` (stable fraction 0.599 below 0.8; P and E rates do not separate).
  The protocol still runs the monitor; placement coefficients are then not interpreted (protocol section 4).
* A new session directory is used, with the same seed and plan, a fresh warm-up, and a full 16-block session. Nothing from the partial session is reused.
* Deviation D2 is recorded in the protocol. No hypothesis, condition, block length or analysis rule changed.
