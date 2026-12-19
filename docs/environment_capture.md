# Environment capture (preflight)

Every `llmlab perf run` session appends `preflight` records to `trials.jsonl`:

* one with `scope: "session"` before anything is loaded;
* one with `scope: "group"` before each model load. It also holds
  `model_context`: model key, repository, pinned revision, load configuration,
  quantization, requested attention implementation and the memory estimate.

The model-level facts measured after loading (the actual attention implementation,
parameter dtype, bitsandbytes layer counts and memory) are in the `load` record that follows.

Run `uv run llmlab preflight --init-cuda` to print the same capture without
running an experiment.

## What is captured automatically

| Item | Source | Notes |
|---|---|---|
| Windows power plan | `powercfg /getactivescheme` | GUID and name |
| Windows 11 power mode (AC and DC) | registry `HKLM\SYSTEM\CurrentControlSet\Control\Power\User\PowerSchemes` | Stores the raw GUID. The GUID-to-name mapping is community-documented and not verified. |
| AC or battery | `psutil.sensors_battery()` | `null` on desktops |
| CPU model, logical cores, frequency, 1 s utilization | registry / psutil | |
| System RAM and swap | psutil | |
| GPU name, driver version, driver model (WDDM/TCC) | NVML | |
| CUDA driver API version | NVML | The highest CUDA version the driver supports |
| CUDA runtime and PyTorch versions | torch | |
| GPU temperature, P-state, power draw | NVML | |
| GPU power limits (current, enforced, default, constraints) | NVML | The *current* limit is `NotSupported` on this laptop GPU and is recorded as unavailable. *Enforced* is readable. |
| GPU clocks (current and max) | NVML | |
| GPU clock-event (throttle) reasons | NVML | |
| GPU memory (NVML and torch free/total) | NVML, torch | |
| PCIe link generation and width | NVML | |
| Other GPU compute processes | NVML | count only |
| SDPA backend switches | torch | flash, mem-efficient and math enabled flags, plus the fp16/bf16 reduction setting |
| Windows GPU dedicated/shared usage for this process | PDH counters `\GPU Process Memory(*)` | Direct measurement of sysmem-fallback spill |

Anything that cannot be read appears under `unavailable` with the reason. It is
never silently left out.

## What must be recorded manually

These items cannot be read without vendor SDKs or GUI access. Pass them with
`--manual KEY=VALUE` (repeatable) or in the config under `manual_environment:`.
A value left unset is stored as `null`.

| Key | How to check |
|---|---|
| `nvidia_sysmem_fallback_policy` | NVIDIA Control Panel → Manage 3D settings → Program Settings → `python.exe` (from the project `.venv`) → *CUDA - Sysmem Fallback Policy*. The current decision (2026-12-19) is to keep the driver default (fallback enabled). |
| `vendor_performance_mode` | Laptop vendor utility (fan or performance profile), if installed |
| `display_attached_gpu` | Is the internal display driven by the NVIDIA GPU (MUX switch / Advanced Optimus)? |
| `background_workload` | GPU-using applications left open during the run |

Example:

```powershell
uv run llmlab perf run --config configs/experiments/<file>.yaml `
  --manual nvidia_sysmem_fallback_policy="driver default" `
  --manual background_workload="VS Code only"
```

## Observed on 2026-12-19 (this machine)

* While on battery, NVML reported an enforced power limit of 30 W (default 60 W,
  allowed range 1–75 W). The clock-event reasons included `sw_power_cap`. The
  earlier exploratory runs were recorded on AC, so battery-powered measurements
  are not comparable with them. Confirmatory protocols set `require_ac_power: true`.
  The runner checks this at the start of the session and before every trial,
  and records an aborted preflight if the check fails.
* PDH spill detection was validated: allocating about 4 GiB on the 4 GiB GPU raised this
  process's *Shared Usage* from 76 MiB to 460 MiB, while torch reserved 4098 MiB.
