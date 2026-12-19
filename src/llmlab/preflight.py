"""Pre-experiment environment capture.

``capture()`` records everything about the host state that can be read
programmatically, and **explicitly lists what could not be read and why**.
Settings that cannot be detected are listed under ``manual`` with
instructions. Values can be supplied with ``llmlab perf run --manual KEY=VALUE``.

Output structure::

    {"captured_at": ..., "values": {...}, "unavailable": {key: reason},
     "manual": {key: {"value": str | None, "how_to_check": str}}}
"""

from __future__ import annotations

import subprocess
import sys
import time
from typing import Any

from llmlab.tracking import utc_now

# Windows 11 "power mode" overlay GUIDs. This mapping is widely documented but
# has not been verified against an official Microsoft source here, so the raw
# GUID is always stored next to the name.
POWER_OVERLAYS = {
    "961cc777-2547-4f9d-8174-7d86181b8a7a": "best_power_efficiency",
    "00000000-0000-0000-0000-000000000000": "balanced",
    "ded574b5-45a0-4f42-8737-46345c09c238": "best_performance",
}

MANUAL_SETTINGS = {
    "nvidia_sysmem_fallback_policy": (
        "NVIDIA Control Panel > Manage 3D settings > Program Settings > python.exe > "
        "'CUDA - Sysmem Fallback Policy'. Record 'Driver Default', 'Prefer Sysmem Fallback' "
        "or 'Prefer No Sysmem Fallback'. NVML and NVAPI-free tools cannot read it."
    ),
    "vendor_performance_mode": (
        "Laptop vendor utility (for example Lenovo Vantage, Armoury Crate, Omen Gaming Hub, "
        "MSI Center) fan/performance profile, if installed."
    ),
    "display_attached_gpu": (
        "Whether the internal display is driven by the NVIDIA GPU (MUX/Advanced Optimus) or "
        "the integrated GPU. Check NVIDIA Control Panel > Display or the vendor utility."
    ),
    "background_workload": (
        "Applications open during the run (browsers, video, games). Close GPU-using apps "
        "and record what remained open."
    ),
}


class _Capture:
    def __init__(self) -> None:
        self.values: dict[str, Any] = {}
        self.unavailable: dict[str, str] = {}

    def put(self, key: str, fn: Any, *args: Any) -> None:
        try:
            value = fn(*args)
        except Exception as error:  # noqa: BLE001 - reason is recorded
            self.unavailable[key] = f"{type(error).__name__}: {str(error)[:200]}"
            return
        if value is None:
            self.unavailable.setdefault(key, "not reported by the source")
        else:
            self.values[key] = value


def _windows_power(cap: _Capture) -> None:
    if sys.platform != "win32":
        cap.unavailable["windows_power_plan"] = "not Windows"
        return

    def scheme() -> dict[str, str]:
        out = subprocess.run(
            ["powercfg", "/getactivescheme"], capture_output=True, text=True, timeout=10, check=True
        ).stdout.strip()
        guid = out.split(":", 1)[1].split()[0]
        name = out[out.find("(") + 1 : out.rfind(")")] if "(" in out else None
        return {"guid": guid, "name": name}

    def overlay(value_name: str) -> dict[str, str]:
        import winreg

        key = winreg.OpenKey(
            winreg.HKEY_LOCAL_MACHINE,
            r"SYSTEM\CurrentControlSet\Control\Power\User\PowerSchemes",
        )
        guid, _ = winreg.QueryValueEx(key, value_name)
        return {"guid": guid, "name_by_known_guid": POWER_OVERLAYS.get(guid.lower(), "unknown")}

    cap.put("windows_power_plan", scheme)
    cap.put("windows_power_mode_ac", overlay, "ActiveOverlayAcPowerScheme")
    cap.put("windows_power_mode_dc", overlay, "ActiveOverlayDcPowerScheme")


def _host(cap: _Capture) -> None:
    import psutil

    from llmlab.env import _cpu_name

    def battery() -> dict[str, Any] | None:
        b = psutil.sensors_battery()
        if b is None:
            return None
        return {"ac_power": bool(b.power_plugged), "battery_percent": b.percent}

    cap.put("power_source", battery)
    cap.put("cpu_model", _cpu_name)
    cap.put("cpu_logical_cores", psutil.cpu_count, True)
    cap.put("cpu_utilization_pct_1s", psutil.cpu_percent, 1.0)
    cap.put("cpu_frequency_mhz", lambda: psutil.cpu_freq()._asdict())

    def ram() -> dict[str, float]:
        vm, sw = psutil.virtual_memory(), psutil.swap_memory()
        return {
            "total_gib": round(vm.total / 2**30, 2),
            "available_gib": round(vm.available / 2**30, 2),
            "used_pct": vm.percent,
            "swap_used_gib": round(sw.used / 2**30, 2),
        }

    cap.put("system_ram", ram)


def _nvml(cap: _Capture, index: int = 0) -> None:
    try:
        import pynvml as nv

        nv.nvmlInit()
        h = nv.nvmlDeviceGetHandleByIndex(index)
    except Exception as error:  # noqa: BLE001
        for key in ("gpu_driver_version", "gpu_temperature_c", "gpu_power_limits", "gpu_clocks_mhz"):
            cap.unavailable[key] = f"NVML unavailable: {error}"
        return

    def text(value: Any) -> str:
        return value.decode() if isinstance(value, bytes) else str(value)

    cap.put("gpu_name", lambda: text(nv.nvmlDeviceGetName(h)))
    cap.put("gpu_driver_version", lambda: text(nv.nvmlSystemGetDriverVersion()))

    def cuda_driver() -> str:
        v = nv.nvmlSystemGetCudaDriverVersion()
        return f"{v // 1000}.{(v % 1000) // 10}"

    cap.put("cuda_driver_api_version", cuda_driver)
    cap.put("gpu_driver_model", lambda: {0: "WDDM", 1: "TCC"}.get(nv.nvmlDeviceGetDriverModel(h)[0], "unknown"))
    cap.put("gpu_temperature_c", nv.nvmlDeviceGetTemperature, h, nv.NVML_TEMPERATURE_GPU)
    cap.put("gpu_pstate", nv.nvmlDeviceGetPerformanceState, h)
    cap.put("gpu_power_draw_w", lambda: nv.nvmlDeviceGetPowerUsage(h) / 1000)
    cap.put("gpu_power_limit_w", lambda: nv.nvmlDeviceGetPowerManagementLimit(h) / 1000)
    cap.put("gpu_enforced_power_limit_w", lambda: nv.nvmlDeviceGetEnforcedPowerLimit(h) / 1000)
    cap.put("gpu_default_power_limit_w", lambda: nv.nvmlDeviceGetPowerManagementDefaultLimit(h) / 1000)
    cap.put(
        "gpu_power_limit_constraints_w",
        lambda: [v / 1000 for v in nv.nvmlDeviceGetPowerManagementLimitConstraints(h)],
    )
    cap.put(
        "gpu_clocks_mhz",
        lambda: {
            "graphics": nv.nvmlDeviceGetClockInfo(h, nv.NVML_CLOCK_GRAPHICS),
            "sm": nv.nvmlDeviceGetClockInfo(h, nv.NVML_CLOCK_SM),
            "memory": nv.nvmlDeviceGetClockInfo(h, nv.NVML_CLOCK_MEM),
        },
    )
    cap.put(
        "gpu_max_clocks_mhz",
        lambda: {
            "graphics": nv.nvmlDeviceGetMaxClockInfo(h, nv.NVML_CLOCK_GRAPHICS),
            "memory": nv.nvmlDeviceGetMaxClockInfo(h, nv.NVML_CLOCK_MEM),
        },
    )
    cap.put(
        "gpu_memory_mib",
        lambda: {
            k: round(getattr(nv.nvmlDeviceGetMemoryInfo(h), k) / 2**20, 1) for k in ("total", "used", "free")
        },
    )
    cap.put(
        "gpu_pcie_link",
        lambda: {
            "gen_current": nv.nvmlDeviceGetCurrPcieLinkGeneration(h),
            "gen_max": nv.nvmlDeviceGetMaxPcieLinkGeneration(h),
            "width_current": nv.nvmlDeviceGetCurrPcieLinkWidth(h),
            "width_max": nv.nvmlDeviceGetMaxPcieLinkWidth(h),
        },
    )

    def reasons() -> list[str]:
        from llmlab.telemetry import decode_throttle_reasons

        fn = getattr(nv, "nvmlDeviceGetCurrentClocksEventReasons", None) or nv.nvmlDeviceGetCurrentClocksThrottleReasons
        return decode_throttle_reasons(int(fn(h)))

    cap.put("gpu_clock_event_reasons", reasons)

    def compute_procs() -> int:
        return len(nv.nvmlDeviceGetComputeRunningProcesses(h))

    cap.put("gpu_compute_process_count", compute_procs)
    try:
        nv.nvmlShutdown()
    except Exception:
        pass


def _torch(cap: _Capture) -> None:
    def info() -> dict[str, Any]:
        import torch

        out: dict[str, Any] = {
            "torch_version": torch.__version__,
            "cuda_runtime": torch.version.cuda,
            "cuda_available": torch.cuda.is_available(),
        }
        if torch.cuda.is_available():
            free, total = torch.cuda.mem_get_info()
            out.update(
                free_vram_mib=round(free / 2**20, 1),
                total_vram_mib=round(total / 2**20, 1),
                flash_sdp_enabled=torch.backends.cuda.flash_sdp_enabled(),
                mem_efficient_sdp_enabled=torch.backends.cuda.mem_efficient_sdp_enabled(),
                math_sdp_enabled=torch.backends.cuda.math_sdp_enabled(),
            )
            fn = getattr(torch.backends.cuda, "fp16_bf16_reduction_math_sdp_allowed", None)
            if fn is not None:
                out["fp16_bf16_reduction_math_sdp_allowed"] = fn()
        return out

    cap.put("torch", info)


def _windows_gpu_memory(cap: _Capture) -> None:
    from llmlab.winpdh import PdhGpuMemory

    pdh = PdhGpuMemory()
    if not pdh.available:
        cap.unavailable["windows_gpu_shared_memory"] = pdh.error or "PDH unavailable"
        return
    reading = pdh.read()
    pdh.close()
    if not reading or reading.get("luid") is None:
        cap.unavailable["windows_gpu_shared_memory"] = (
            "no GPU memory counters for this process yet (CUDA not initialised)"
        )
    else:
        cap.values["windows_gpu_shared_memory"] = reading


def capture(
    manual: dict[str, str] | None = None,
    model_context: dict[str, Any] | None = None,
    include_cpu_sample: bool = True,
) -> dict[str, Any]:
    """Capture the environment now. ``model_context`` adds model/load details."""
    cap = _Capture()
    start = time.perf_counter()
    _windows_power(cap)
    if include_cpu_sample:
        _host(cap)
    _nvml(cap)
    _torch(cap)
    _windows_gpu_memory(cap)
    manual = manual or {}
    return {
        "captured_at": utc_now(),
        "capture_seconds": round(time.perf_counter() - start, 3),
        "values": cap.values,
        "unavailable": cap.unavailable,
        "manual": {
            key: {"value": manual.get(key), "how_to_check": how}
            for key, how in MANUAL_SETTINGS.items()
        }
        | {k: {"value": v, "how_to_check": "user supplied"} for k, v in manual.items() if k not in MANUAL_SETTINGS},
        "model_context": model_context,
    }
