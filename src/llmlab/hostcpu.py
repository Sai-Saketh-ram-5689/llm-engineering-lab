"""Read-only host-CPU placement probes (Windows; graceful no-ops elsewhere).

Motivation: in Phase 2B some trials ran in a slow host regime. In it, TPOT was about 2×
and the GPU waited at low clocks while total CPU utilization did not rise. One candidate
is the launching thread being scheduled on efficiency cores or power-throttled (EcoQoS)
when the machine is otherwise idle. These probes record evidence for or against that.
They change no setting.

* :func:`efficiency_classes`: per logical processor, from ``GetSystemCpuSetInformation``.
  A higher class means a more performant core (P-cores > E-cores on hybrid CPUs).
* :func:`current_processor`: ``GetCurrentProcessorNumber`` for the calling thread.
* :func:`power_throttling_state`: ``GetProcessInformation(ProcessPowerThrottling)`` for this
  process. It reports what the process requested, not what the scheduler decided.
* :class:`CallProbe`: samples the processor number and per-core utilization around a call.
"""

from __future__ import annotations

import ctypes
import sys
from functools import lru_cache
from typing import Any

_WIN = sys.platform == "win32"


@lru_cache(maxsize=1)
def efficiency_classes() -> list[int] | None:
    if not _WIN:
        return None
    try:
        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        needed = ctypes.c_ulong(0)
        k32.GetSystemCpuSetInformation(None, 0, ctypes.byref(needed), None, 0)
        buf = (ctypes.c_ubyte * needed.value)()
        if not k32.GetSystemCpuSetInformation(buf, needed, ctypes.byref(needed), None, 0):
            return None
        raw = bytes(buf)
        out: dict[int, int] = {}
        off = 0
        while off + 8 <= len(raw):
            size = int.from_bytes(raw[off:off + 4], "little")
            typ = int.from_bytes(raw[off + 4:off + 8], "little")
            if size == 0:
                break
            if typ == 0 and size >= 20:  # CpuSetInformation
                logical = raw[off + 14]
                out[logical] = raw[off + 18]
            off += size
        return [out[i] for i in sorted(out)] if out else None
    except (OSError, AttributeError, KeyError):
        return None


def current_processor() -> int | None:
    if not _WIN:
        return None
    try:
        return int(ctypes.windll.kernel32.GetCurrentProcessorNumber())
    except (OSError, AttributeError):
        return None


class _ThrottleState(ctypes.Structure):
    _fields_ = [("Version", ctypes.c_ulong), ("ControlMask", ctypes.c_ulong), ("StateMask", ctypes.c_ulong)]


def power_throttling_state() -> dict[str, Any] | None:
    if not _WIN:
        return None
    try:
        k32 = ctypes.windll.kernel32
        state = _ThrottleState(1, 0, 0)
        ok = k32.GetProcessInformation(k32.GetCurrentProcess(), 4, ctypes.byref(state), ctypes.sizeof(state))
        if not ok:
            return {"available": False}
        return {"available": True, "control_mask": state.ControlMask, "state_mask": state.StateMask,
                "execution_speed_throttling_requested": bool(state.ControlMask & 1 and state.StateMask & 1)}
    except (OSError, AttributeError):
        return None


def describe() -> dict[str, Any]:
    classes = efficiency_classes()
    top = max(classes) if classes else None
    return {"efficiency_classes": classes,
            "performance_cores": [i for i, c in enumerate(classes or []) if c == top] if classes else None,
            "power_throttling": power_throttling_state()}


class CallProbe:
    """``with CallProbe() as p: work()``; then ``p.result`` holds the placement and per-core utilization."""

    def __init__(self) -> None:
        self.result: dict[str, Any] = {}
        try:
            import psutil

            self._psutil = psutil
        except ImportError:
            self._psutil = None

    def __enter__(self) -> "CallProbe":
        if self._psutil:
            self._psutil.cpu_percent(percpu=True)
        self._before = current_processor()
        return self

    def __exit__(self, *exc: object) -> None:
        after = current_processor()
        classes = efficiency_classes()
        top = max(classes) if classes else None

        def cls(i: int | None) -> int | None:
            return None if i is None or not classes or i >= len(classes) else classes[i]

        self.result = {"cpu_before": self._before, "cpu_after": after,
                       "on_performance_core": None if top is None or after is None else cls(after) == top,
                       "percpu_util": self._psutil.cpu_percent(percpu=True) if self._psutil else None}
