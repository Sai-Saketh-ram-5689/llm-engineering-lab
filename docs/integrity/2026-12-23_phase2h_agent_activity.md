# Phase 2H: agent activity during the 2026-12-23 monitoring session

## What happened
Protocol section 5 requires that while the monitor runs, the agent issues no tool calls apart from a sleep-based wait for
completion, and that its activity is checked afterwards from the session transcript timestamps. Host activity is a measured
factor in this study, so agent activity during a session is a contaminant, not a neutral background.

The pipeline started monitoring session `20261223T175208Z` at 2026-12-23T17:52:46Z. The user then asked (at about 17:53Z) for an
overnight continuation to be prepared and launched before they left. Preparing it required reading source files and writing new
scripts between about 17:53Z and 18:20Z, inside the 64-minute monitoring window. The agent's own transcript timestamps are the
evidence; the activity was file reads and writes plus short shell commands on the same host, with no GPU work.

## Consequence and handling
* Session `20261223T175208Z` is annotated `exploratory_only` in `results/diagnostics/phase2h_host_scheduling/session_annotations.json`,
  with the activity window and file hashes. It is **excluded from the registered analysis** and kept as evidence. Any analysis
  output produced for it by the pipeline is exploratory.
* A clean session is run afterwards by `scripts/run_clean_2h_monitor.py`, started from the detached overnight driver while no
  agent session is active, with the step-0 calibration reused unchanged. Only that session feeds the registered analysis.
* No hypothesis, condition, seed, block length or analysis rule changed. Deviation D3 records this in the protocol.

## Residual limitation
The clean session is started by a detached local process; the guarantee of agent idleness rests on the Claude session being
inactive overnight, which can be checked from the transcript timestamps and from `results/runs/overnight_log.jsonl`
(the driver logs only stage boundaries). Step-0 calibration remains unreliable on this host, so placement coefficients are not
interpreted in either session.
