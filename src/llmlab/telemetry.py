"""Background GPU/CPU telemetry sampling.

GPU metrics come from NVML (``nvidia-ml-py``) rather than parsing
``nvidia-smi`` output. When ``nvidia-smi`` writes to a pipe its stdout is
block-buffered, so receipt times can lag sample times by seconds. NVML calls
return immediately, so each sample is stamped with ``time.perf_counter()``,
the same clock used for inference timing.

Caveats (also documented in docs/experimental_protocol.md):

* NVML utilisation is averaged by the driver over a device-specific window
  (typically 1/6 s to 1 s). It is not instantaneous.
* Power is the driver-reported board power. On laptop GPUs it can be
  coarse or smoothed.
* The total-energy counter is only available on some GPUs. When it is
  missing, energy is integrated from power samples (trapezoidal rule) and
  marked ``energy_method="integrated_power"``.
"""

from __future__ import annotations

import csv
import threading
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

THROTTLE_REASONS = {
    0x1: "gpu_idle",
    0x2: "applications_clocks_setting",
    0x4: "sw_power_cap",
    0x8: "hw_slowdown",
    0x10: "sync_boost",
    0x20: "sw_thermal_slowdown",
    0x40: "hw_thermal_slowdown",
    0x80: "hw_power_brake_slowdown",
    0x100: "display_clock_setting",
}


def decode_throttle_reasons(mask: int) -> list[str]:
    """Translate an NVML clock-event bitmask into reason names."""
    return [name for bit, name in THROTTLE_REASONS.items() if mask & bit]


@dataclass
class Sample:
    """One telemetry sample."""

    t: float  # perf_counter seconds
    wall: float  # epoch seconds
    gpu_util_pct: float | None = None
    mem_util_pct: float | None = None
    gpu_mem_used_mib: float | None = None
    temperature_c: float | None = None
    power_w: float | None = None
    graphics_clock_mhz: float | None = None
    memory_clock_mhz: float | None = None
    pstate: int | None = None
    throttle_mask: int | None = None
    cpu_util_pct: float | None = None
    process_rss_mib: float | None = None
    system_ram_used_mib: float | None = None
    win_proc_dedicated_mib: float | None = None
    win_proc_shared_mib: float | None = None
    win_adapter_shared_mib: float | None = None


class _Nvml:
    """Thin NVML wrapper that degrades to ``None`` values on any failure."""

    def __init__(self, index: int = 0) -> None:
        self.available = False
        self.energy_supported = False
        try:
            import pynvml

            pynvml.nvmlInit()
            self._nv = pynvml
            self._handle = pynvml.nvmlDeviceGetHandleByIndex(index)
            self.available = True
        except Exception:  # NVML missing, driver missing, no GPU
            return
        try:
            self._nv.nvmlDeviceGetTotalEnergyConsumption(self._handle)
            self.energy_supported = True
        except Exception:
            self.energy_supported = False

    def energy_mj(self) -> int | None:
        if not (self.available and self.energy_supported):
            return None
        try:
            return int(self._nv.nvmlDeviceGetTotalEnergyConsumption(self._handle))
        except Exception:
            return None

    def read(self, sample: Sample) -> None:
        if not self.available:
            return
        nv, h = self._nv, self._handle

        def safe(fn: Any, *args: Any) -> Any:
            try:
                return fn(*args)
            except Exception:
                return None

        util = safe(nv.nvmlDeviceGetUtilizationRates, h)
        if util is not None:
            sample.gpu_util_pct = float(util.gpu)
            sample.mem_util_pct = float(util.memory)
        mem = safe(nv.nvmlDeviceGetMemoryInfo, h)
        if mem is not None:
            sample.gpu_mem_used_mib = mem.used / 2**20
        temp = safe(nv.nvmlDeviceGetTemperature, h, nv.NVML_TEMPERATURE_GPU)
        sample.temperature_c = None if temp is None else float(temp)
        power = safe(nv.nvmlDeviceGetPowerUsage, h)
        sample.power_w = None if power is None else power / 1000.0
        gclk = safe(nv.nvmlDeviceGetClockInfo, h, nv.NVML_CLOCK_GRAPHICS)
        sample.graphics_clock_mhz = None if gclk is None else float(gclk)
        mclk = safe(nv.nvmlDeviceGetClockInfo, h, nv.NVML_CLOCK_MEM)
        sample.memory_clock_mhz = None if mclk is None else float(mclk)
        sample.pstate = safe(nv.nvmlDeviceGetPerformanceState, h)
        reasons_fn = getattr(nv, "nvmlDeviceGetCurrentClocksEventReasons", None) or getattr(
            nv, "nvmlDeviceGetCurrentClocksThrottleReasons", None
        )
        if reasons_fn is not None:
            mask = safe(reasons_fn, h)
            sample.throttle_mask = None if mask is None else int(mask)

    def close(self) -> None:
        if self.available:
            try:
                self._nv.nvmlShutdown()
            except Exception:
                pass


class TelemetrySampler:
    """Samples GPU (NVML) and CPU/RAM (psutil) on a background thread.

    Usage::

        with TelemetrySampler(interval_s=0.1) as sampler:
            t0 = time.perf_counter(); e0 = sampler.energy_mj()
            ...  # workload
            t1 = time.perf_counter(); e1 = sampler.energy_mj()
            stats = sampler.window_stats(t0, t1, e0, e1)
    """

    def __init__(self, interval_s: float = 0.1, gpu_index: int = 0, windows_counters: bool = True) -> None:
        self.interval_s = interval_s
        self._nvml = _Nvml(gpu_index)
        self._pdh = None
        if windows_counters:
            from llmlab.winpdh import PdhGpuMemory

            pdh = PdhGpuMemory()
            self._pdh = pdh if pdh.available else None
        self._samples: list[Sample] = []
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        try:
            import psutil

            self._psutil = psutil
            self._process = psutil.Process()
            psutil.cpu_percent(interval=None)  # prime the counter
        except ImportError:
            self._psutil = None
            self._process = None

    @property
    def gpu_available(self) -> bool:
        """True when NVML could be initialised."""
        return self._nvml.available

    @property
    def energy_counter_supported(self) -> bool:
        """True when the NVML total-energy counter is readable."""
        return self._nvml.energy_supported

    def energy_mj(self) -> int | None:
        """Current cumulative GPU energy in millijoules, when supported."""
        return self._nvml.energy_mj()

    @property
    def windows_counters_available(self) -> bool:
        """True when Windows PDH GPU memory counters are readable."""
        return self._pdh is not None

    def gpu_memory_counters(self) -> dict[str, Any] | None:
        """Immediate Windows GPU memory reading (direct spill measurement)."""
        if self._pdh is None:
            return None
        with self._lock:
            return self._pdh.read()

    def gpu_temperature(self) -> float | None:
        """Immediate GPU temperature reading (for thermal guards)."""
        sample = Sample(t=0.0, wall=0.0)
        self._nvml.read(sample)
        return sample.temperature_c

    def _sample_once(self) -> None:
        sample = Sample(t=time.perf_counter(), wall=time.time())
        self._nvml.read(sample)
        if self._pdh is not None:
            with self._lock:
                reading = self._pdh.read()
            if reading and reading.get("luid"):
                sample.win_proc_dedicated_mib = reading["proc_dedicated_mib"]
                sample.win_proc_shared_mib = reading["proc_shared_mib"]
                sample.win_adapter_shared_mib = reading["adapter_shared_mib"]
        if self._psutil is not None:
            sample.cpu_util_pct = self._psutil.cpu_percent(interval=None)
            sample.process_rss_mib = self._process.memory_info().rss / 2**20
            sample.system_ram_used_mib = self._psutil.virtual_memory().used / 2**20
        with self._lock:
            self._samples.append(sample)

    def _loop(self) -> None:
        next_tick = time.perf_counter()
        while not self._stop.is_set():
            self._sample_once()
            next_tick += self.interval_s
            delay = next_tick - time.perf_counter()
            if delay > 0:
                self._stop.wait(delay)
            else:
                next_tick = time.perf_counter()

    def start(self) -> "TelemetrySampler":
        """Start background sampling."""
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, name="telemetry", daemon=True)
        self._thread.start()
        return self

    def stop(self) -> None:
        """Stop sampling and release NVML."""
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5)
        self._nvml.close()
        if self._pdh is not None:
            self._pdh.close()

    def __enter__(self) -> "TelemetrySampler":
        return self.start()

    def __exit__(self, *exc: object) -> None:
        self.stop()

    def samples(self) -> list[Sample]:
        """Snapshot of all samples collected so far."""
        with self._lock:
            return list(self._samples)

    def window_stats(
        self,
        t0: float,
        t1: float,
        energy_start_mj: int | None = None,
        energy_end_mj: int | None = None,
    ) -> dict[str, Any]:
        """Aggregate samples whose timestamp lies in ``[t0, t1]``."""
        return summarize_window(self.samples(), t0, t1, energy_start_mj, energy_end_mj)

    def write_csv(self, path: Path) -> None:
        """Append all samples to ``path`` (header written once)."""
        rows = [asdict(s) for s in self.samples()]
        if not rows:
            return
        new_file = not path.exists()
        with path.open("a", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            if new_file:
                writer.writeheader()
            writer.writerows(rows)


def _mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def summarize_window(
    samples: list[Sample],
    t0: float,
    t1: float,
    energy_start_mj: int | None = None,
    energy_end_mj: int | None = None,
) -> dict[str, Any]:
    """Pure aggregation used by :meth:`TelemetrySampler.window_stats`."""
    window = [s for s in samples if t0 <= s.t <= t1]

    def col(name: str) -> list[float]:
        return [getattr(s, name) for s in window if getattr(s, name) is not None]

    util, temp, power = col("gpu_util_pct"), col("temperature_c"), col("power_w")
    gclk, mclk, cpu = col("graphics_clock_mhz"), col("memory_clock_mhz"), col("cpu_util_pct")
    mem_used, rss, ram = col("gpu_mem_used_mib"), col("process_rss_mib"), col("system_ram_used_mib")
    win_ded, win_shared = col("win_proc_dedicated_mib"), col("win_proc_shared_mib")

    mask = 0
    for s in window:
        if s.throttle_mask:
            mask |= s.throttle_mask

    energy_j: float | None = None
    method: str | None = None
    if energy_start_mj is not None and energy_end_mj is not None and energy_end_mj >= energy_start_mj:
        energy_j = (energy_end_mj - energy_start_mj) / 1000.0
        method = "nvml_energy_counter"
    else:
        timed = [(s.t, s.power_w) for s in window if s.power_w is not None]
        if len(timed) >= 2:
            energy_j = sum(
                (b[0] - a[0]) * (a[1] + b[1]) / 2.0 for a, b in zip(timed[:-1], timed[1:])
            )
            method = "integrated_power"

    return {
        "telemetry_samples": len(window),
        "gpu_util_mean_pct": _mean(util),
        "gpu_util_max_pct": max(util) if util else None,
        "gpu_temp_mean_c": _mean(temp),
        "gpu_temp_max_c": max(temp) if temp else None,
        "gpu_power_mean_w": _mean(power),
        "gpu_power_max_w": max(power) if power else None,
        "gpu_graphics_clock_mean_mhz": _mean(gclk),
        "gpu_graphics_clock_min_mhz": min(gclk) if gclk else None,
        "gpu_memory_clock_mean_mhz": _mean(mclk),
        "gpu_device_mem_used_max_mib": max(mem_used) if mem_used else None,
        "gpu_pstates": sorted({s.pstate for s in window if s.pstate is not None}),
        "gpu_throttle_mask": mask,
        "gpu_throttle_reasons": decode_throttle_reasons(mask),
        "cpu_util_mean_pct": _mean(cpu),
        "process_rss_max_mib": max(rss) if rss else None,
        "system_ram_used_max_mib": max(ram) if ram else None,
        "win_proc_dedicated_max_mib": max(win_ded) if win_ded else None,
        "win_proc_shared_max_mib": max(win_shared) if win_shared else None,
        "gpu_energy_j": energy_j,
        "energy_method": method,
    }
