# Phase 2D-F: native crash at process exit (2026-12-22)

Run: `results/confirmatory/phase2d_backends/20261221T191750Z`. Pipeline exit code 3221225477 (`0xC0000005`, access violation) after 8.9 min.
All original files are preserved and were committed unchanged (`2951ca2`).

## 1. What the data show (not the exit code)

* `raw.jsonl` has 448 records, all parse. All 4 registered blocks have `block_start` and `block_end`; every timed cell has the planned 5 rounds
  (timed 250 = 2 blocks x 4 SDPA arms x 5 lengths x 5 rounds + 2 blocks x eager x 5 x 5; extended 8 cells x 5; cold 50, memory 50, profile 25, attribution 10, extended memory 8).
  All records have status `ok`; no `*_skip` records. `post_complete` and `session_end: complete` were written at 19:26:25.458Z.
* Windows Application log (event 1000): faulting module `torch_cpu.dll`, offset `0xacc69ba`, exception `0xc0000005`, 19:26:26Z, i.e. about 1 s after `session_end`.
  The path printed by `collect()` is in the captured stdout, so `collect()` had returned. `telemetry.csv` was written.
* The profiler `UserWarning` ("Profiler clears events at the end of each cycle...") is only a warning printed earlier; it is not the fault.
* Conclusion: **no observation was lost or truncated.** The run is accepted as the complete registered timing collection. Only the process exit failed.

## 2. Diagnosis (bounded subprocess reproductions; script `scripts/diagnose_exit_crash.py`; raw results in `results/diagnostics/phase2d_exit_crash/`)

Environment: Python 3.12.12, torch 2.11.0+cu128 (CUDA 12.8, cuDNN 9.19.0), NVIDIA driver 610.91, RTX 3050 Laptop 4 GiB, Windows 11.

| Variant (each in its own subprocess) | Crashed |
|---|---|
| Profiler (CPU+CUDA, CPU only), allocator memory history, both, no-profiler control (SDPA on synthetic tensors) | 0/15 |
| Model load/unload; telemetry sampler; preflight capture; host-CPU probe; profile stage (with and without sampler) | 0/12 |
| Preflight capture, host-CPU probe or code-state, each followed by the profile stage; profile stage then sampler CSV write | 0/8 |
| Full `collect()` in smoke mode (real code path) | 3/3 (1 + 2) |
| `collect()` without the profile stage | 0/2 |
| `collect()` without the timing blocks (profile stage kept) | 2/2 |
| ... with `preflight.capture` patched out | 0/7 |
| ... with the NVML sub-step of `capture` removed | 0/3 |
| ... with any other single sub-step of `capture` removed (torch info, Windows GPU memory, Windows power, host) | 12/12 |
| ... keeping NVML initialised (no `nvmlShutdown`) | 10/10 |
| ... `os._exit(0)` after flush | 4/5 |
| ... `TerminateProcess` after flush (valid test; an earlier ctypes call without argtypes was invalid and is not counted) | 0/5 (child exit code 1 via the venv launcher) |

Reading: the crash needs **both** the preflight NVML probe (initialised before CUDA in the same process) **and** the profile stage (torch profiler
on a real model). It is independent of the timing blocks. It occurs in native process teardown (DLL detach; `os._exit` does not avoid it,
`TerminateProcess` does). The exact interaction inside `torch_cpu.dll`/NVML/CUPTI was **not** isolated to a library bug; this is a localized, reproducible
trigger, not a root cause in the DLL. Samples are small (2 to 10 per variant) and the machine state was not varied.

## 3. Handling (no change to measurements)

* `src/llmlab/confirmatory/guarded_collect.py`: runs `collect` in a child process, classifies the run from `raw.jsonl` (not the exit code),
  records every attempt (exit code, hex, meaning, records before/after) in `<run>/guard_attempts.jsonl`, treats a native crash after
  `session_end: complete` as `complete` + `exit_crash_after_complete`, resumes a mid-study native crash with the existing `--resume` mechanism
  (bounded to 2 attempts, only if the attempt added records), never retries an AC stop or an ordinary failure.
* Tests: `tests/test_guarded_collect.py` (7): classification incl. torn last line, signed and unsigned crash codes, crash after complete, crash mid-study then resume,
  no-progress crash not repeated, AC stop not retried, ordinary failure not retried.
* Protocol amendment A3 (docs/protocols/phase2d_attention_backends.md): process supervision only; conditions, order, sample sizes and analyses unchanged.
